//! The CASSCF's orbital Hessian at fixed RDMs, written out over the packed
//! pairs, and its two products.
//!
//! Over the pairs `(r, i)`, r active or virtual and i core, then `(v, t)`, v
//! virtual and t active, in [`Pairs`]' order. With
//!
//! ```text
//! L(pq; rs) = 4 (pq|rs) − (pr|qs) − (ps|qr)
//! ```
//!
//! the two-electron part no active-space integral holds is, γ over the
//! active rows alone,
//!
//! ```text
//! H[ri, sj] = 4 L(ir; js) − 2 Σ_u γ_ru L(iu; js) − 2 Σ_u L(ir; ju) γ_us
//! H[ri, vt] = 2 Σ_u L(ir; uv) γ_ut          H[vt, wu] = 0
//! ```
//!
//! and everything else is one-index terms of h, F^I, F^A, F and γ and the
//! matrix `H_act` over ppaa and papa, `fb_mcscf::hessian`'s table.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut, split_at_mut};
use fb_core_gpu::turn_read;
use rayon::prelude::*;

use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The orbitals' and the fit's counts.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub m: usize,
    pub nc: usize,
    pub a: usize,
    pub q: usize,
}

impl Sizes {
    pub fn occ(&self) -> usize {
        self.nc + self.a
    }
    /// The active and virtual orbitals.
    pub fn rot(&self) -> usize {
        self.m - self.nc
    }
    pub fn vir(&self) -> usize {
        self.m - self.occ()
    }
    /// The pairs with a core orbital, the first ones.
    pub fn core_pairs(&self) -> usize {
        self.nc * self.rot()
    }
    pub fn pairs(&self) -> usize {
        self.core_pairs() + self.a * self.vir()
    }

    /// The build's double-precision flops: the two Gram products, then the
    /// `(ij|rs)` ones, each over the whole rectangle.
    pub fn build_flops(&self) -> f64 {
        let [q, nc, r, a, v] =
            [self.q, self.core_pairs(), self.rot(), self.a, self.vir()].map(|n| n as f64);
        2.0 * q * nc * (nc + r * a) + 2.0 * q * nc * (nc + v * a)
    }

    /// B's transforms' flops, into (all, occ) and (rot, rot).
    pub fn transform_flops(&self, n: usize) -> f64 {
        let [q, n, m, o, r] = [self.q, n, self.m, self.occ(), self.rot()].map(|n| n as f64);
        2.0 * q * n * (o * (n + m) + r * (n + r))
    }

    /// A J/K pass pair's flops a column of today's product
    /// (`docs/casscf_hessian.md`, "H̃'s densities at their own rank"):
    /// K's alone, the shared half-transform left out.
    pub fn today_flops(&self, n: usize) -> f64 {
        let [q, n, o] = [self.q, n, self.occ()].map(|n| n as f64);
        4.0 * q * n * n * o
    }
}

/// B's blocks over the orbitals on the card, and the build's own scratch.
pub struct Blocks<'s> {
    /// `(Q, p, i)`, p any orbital and i occupied.
    pub occ: Part<'s, f64>,
    /// `(Q, r, s)` over the active and virtual orbitals.
    pub rot: Part<'s, f64>,
}

/// The build's scratch past B's blocks, in doubles: the core pairs'
/// B, the core–active rectangle over every rotating row, L's over the
/// pairs, L's columns with an active orbital, and one block.
pub fn scratch_lens(s: &Sizes) -> [usize; 5] {
    let (nc, r) = (s.core_pairs(), s.rot());
    [
        s.q * (nc + r * s.a),
        nc * r * s.a,
        nc * s.vir() * s.a,
        s.pairs() * s.nc * s.a,
        r * r,
    ]
}

/// The two-electron part into `h`, whole and symmetric.
pub fn two_electron(
    gpu: &GpuResources,
    s: &Sizes,
    b: &Blocks<'_>,
    gamma: &Part<'_, f64>,
    scratch: [&mut PartMut<'_, f64>; 5],
    h: &mut PartMut<'_, f64>,
) -> Status {
    let Sizes { m, nc, a, q } = *s;
    let (r, v, cp, n) = (s.rot(), s.vir(), s.core_pairs(), s.pairs());
    let (qi, ri, vi, ai, ci) = (as_i32(q)?, as_i32(r)?, as_i32(v)?, as_i32(a)?, as_i32(nc)?);
    let (cpi, ni) = (as_i32(cp)?, as_i32(n)?);
    let [b_pair, gram, l_ca, kept, block] = scratch;
    gpu.stream().zero(h)?;

    // B over (r, i), i every occupied orbital: the core pairs, then the
    // active columns' every rotating row.
    for i in 0..nc + a {
        gpu.stream().copy_device(
            &mut part_mut(b_pair, q * r * i, q * r),
            &part(&b.occ, q * (nc + m * i), q * r),
        )?;
    }
    let (b_core, b_act) = (part(b_pair, 0, q * cp), part(b_pair, q * cp, q * r * a));

    // 4 L, in h's core block and in l_ca: 16 (ir|js) − 4 (is|jr) from the
    // one Gram product's blocks, then −4 (ij|rs).
    gpu.gemm(
        OP_T, OP_N, cpi, cpi, qi, 1.0, &b_core, qi, &b_core, qi, 0.0, h, ni,
    )?;
    for j in 0..nc {
        for i in 0..nc {
            let at = r * i + n * r * j;
            let len = n * (r - 1) + r;
            gpu.stream()
                .copy_2d(block, ri, &part(h, at, len), ni, ri, ri)?;
            gpu.geam(
                OP_N,
                OP_T,
                ri,
                ri,
                16.0,
                &*block,
                ri,
                -4.0,
                &*block,
                ri,
                &mut part_mut(h, at, len),
                ni,
            )?;
        }
    }
    let rai = as_i32(r * a)?;
    gpu.gemm(
        OP_T, OP_N, cpi, rai, qi, 1.0, &b_core, qi, &b_act, qi, 0.0, gram, cpi,
    )?;
    for u in 0..a {
        for i in 0..nc {
            // (ir|us) at [r, s]: L's is [r, v] and the exchange's [v, r].
            let from = part(gram, r * i + cp * r * u, cp * (r - 1) + r);
            let len = cp * (v - 1) + r;
            gpu.geam(
                OP_N,
                OP_T,
                ri,
                vi,
                16.0,
                &part(&from, cp * a, from.len() - cp * a),
                cpi,
                -4.0,
                &part(&from, a, from.len() - a),
                cpi,
                &mut part_mut(l_ca, r * i + cp * v * u, len),
                cpi,
            )?;
        }
    }
    for j in 0..nc {
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            ri,
            ci,
            qi,
            -4.0,
            &b.rot,
            qi,
            as_i64(q * r)?,
            &part(&b.occ, q * m * j, q * nc),
            qi,
            0,
            1.0,
            &mut part_mut(h, n * r * j, n * (r - 1) + cp),
            ri,
            as_i64(n)?,
            ri,
        )?;
    }
    for u in 0..a {
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            ri,
            ci,
            qi,
            -4.0,
            &part(&b.rot, q * r * a, q * r * v),
            qi,
            as_i64(q * r)?,
            &part(&b.occ, q * m * (nc + u), q * nc),
            qi,
            0,
            1.0,
            &mut part_mut(l_ca, cp * v * u, cp * v),
            ri,
            as_i64(cp)?,
            vi,
        )?;
    }

    // γ on the core block's active rows and columns, each from 4 L's
    // columns as they were: −½ (4 L) Γ and its transpose.
    for i in 0..nc {
        let from = part(h, n * r * i, n * a);
        gpu.stream()
            .copy_device(&mut part_mut(kept, n * a * i, n * a), &from)?;
    }
    for i in 0..nc {
        let l = part(kept, n * a * i, n * a);
        gpu.gemm(
            OP_N,
            OP_N,
            cpi,
            ai,
            ai,
            -0.5,
            &l,
            ni,
            gamma,
            ai,
            1.0,
            &mut part_mut(h, n * r * i, n * a),
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ai,
            cpi,
            ai,
            -0.5,
            gamma,
            ai,
            &l,
            ni,
            1.0,
            &mut part_mut(h, r * i, n * (cp - 1) + a),
            ni,
        )?;
    }

    // ½ (4 L) γ on the active–virtual columns, and the transpose.
    let (mut left, mut right) = split_at_mut(h, n * cp);
    let wide = as_i32(cp * v)?;
    gpu.gemm(
        OP_N, OP_N, wide, ai, ai, 0.5, &*l_ca, wide, gamma, ai, 0.0, gram, wide,
    )?;
    let avi = as_i32(a * v)?;
    gpu.stream()
        .copy_2d(&mut right, ni, &part(gram, 0, cp * v * a), cpi, cpi, avi)?;
    gpu.geam(
        OP_T,
        OP_T,
        avi,
        cpi,
        1.0,
        &right,
        ni,
        0.0,
        &right,
        ni,
        &mut part_mut(&mut left, cp, n * (cp - 1) + a * v),
        ni,
    )
}

/// `H_act[(p, u), (r, v)] = Σ_wx (pr|wx) Γ_wxuv + (pw|rx) (Γ_uwxv + Γ_wuxv)`
/// into `h_act`, `big` of `a⁴`: `fb_mcscf::hessian::build`'s `gathered_rdm`
/// and `active_hessian`, private there, copied at b4fa3573e.
pub fn active_hessian(
    gpu: &GpuResources,
    s: &Sizes,
    gamma2: &Part<'_, f64>,
    (ppaa, papa): (&Part<'_, f64>, &Part<'_, f64>),
    big: &mut PartMut<'_, f64>,
    h_act: &mut PartMut<'_, f64>,
) -> Status {
    let Sizes { m, a, .. } = *s;
    let (m2, a2) = (m * m, a * a);
    let (mi, ai, a2i) = (as_i32(m)?, as_i32(a)?, as_i32(a2)?);
    for v in 0..a {
        for x in 0..a {
            let from = part(gamma2, a2 * (x + a * v), a2);
            let at = a * x + a2 * a * v;
            let len = big.len() - at;
            gpu.geam(
                OP_N,
                OP_T,
                ai,
                ai,
                1.0,
                &from,
                ai,
                1.0,
                &from,
                ai,
                &mut part_mut(big, at, len),
                a2i,
            )?;
        }
    }
    for v in 0..a {
        let mut block = part_mut(h_act, m2 * a * v, m2 * a);
        for (integral, rdm, beta) in [
            (ppaa, part(gamma2, a2 * a * v, a2 * a), 0.0),
            (papa, part(big, a2 * a * v, a2 * a), 1.0),
        ] {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                ai,
                a2i,
                1.0,
                integral,
                as_i32(m2)?,
                as_i64(m)?,
                &rdm,
                a2i,
                0,
                beta,
                &mut block,
                mi,
                as_i64(m * a)?,
                mi,
            )?;
        }
    }
    Ok(())
}

/// What the terms with no J or K read, on the host.
pub struct Point<'h> {
    pub h: &'h [f64],
    pub inactive: &'h [f64],
    pub active: &'h [f64],
    pub generalized: &'h [f64],
    pub gamma: &'h [f64],
    pub h_act: &'h [f64],
}

/// The terms with no J or K, added to the columns of `into` from column
/// `first` on: each column's κ is one pair's, so a term of
/// `fb_mcscf::hessian`'s table is a row or a column of a matrix, some
/// `n_mo n_act` elements in all.
pub fn add_one_index(s: &Sizes, pairs: &Pairs, p: &Point<'_>, first: usize, into: &mut [f64]) {
    let Sizes { m, nc, a, .. } = *s;
    let n = s.pairs();
    let no = s.occ();
    // The pair of each column, and each element of X₂'s row and sign.
    let mut of = vec![(0, 0); n];
    let mut place = vec![usize::MAX; m * m];
    for c in 0..m {
        for r in c + 1..m {
            if let Some(at) = pairs.position(r, c) {
                of[at] = (r, c);
                place[r + m * c] = at;
            }
        }
    }
    let active = |x: usize| (nc..no).contains(&x).then(|| x - nc);
    let d = |x: usize, y: usize| match (active(x), active(y)) {
        (Some(t), Some(u)) => p.gamma[t + a * u],
        _ if x == y && x < nc => 2.0,
        _ => 0.0,
    };
    let sym = |x: usize, y: usize| 0.5 * (p.generalized[x + m * y] + p.generalized[y + m * x]);
    let v_c = |x: usize, y: usize| p.inactive[x + m * y] - p.h[x + m * y];
    let (of, place) = (&of, &place);
    into.par_chunks_mut(n).enumerate().for_each(|(at, out)| {
        let (hi, lo) = of[first + at];
        // H x = 2 (X₂ − X₂ᵀ) packed.
        let mut put = |row: usize, col: usize, x: f64| {
            if let Some(y) = out.get_mut(place[row + m * col]) {
                *y += 2.0 * x;
            }
            if let Some(y) = out.get_mut(place[col + m * row]) {
                *y -= 2.0 * x;
            }
        };
        for x in 0..m {
            // h κ D: κ's (hi, lo) is 1 and its (lo, hi) −1.
            for y in 0..no {
                let (b, c) = (d(lo, y), d(hi, y));
                if b != 0.0 || c != 0.0 {
                    put(x, y, p.h[x + m * hi] * b - p.h[x + m * lo] * c);
                }
            }
            // −½ (F + Fᵀ) κ.
            put(x, lo, -sym(x, hi));
            put(x, hi, sym(x, lo));
            // 2 κ[core, rot] (V^c + V^a).
            if lo < nc {
                put(lo, x, -2.0 * (v_c(hi, x) + p.active[hi + m * x]));
            }
            // γ κ[act, :] V^c.
            for t in 0..a {
                if let Some(u) = active(hi) {
                    put(nc + t, x, p.gamma[t + a * u] * v_c(lo, x));
                }
                if let Some(u) = active(lo) {
                    put(nc + t, x, -p.gamma[t + a * u] * v_c(hi, x));
                }
                // H_act vec(κ[:, act]).
                let row = x + m * t;
                if let Some(u) = active(lo) {
                    put(x, nc + t, p.h_act[row + m * a * (hi + m * u)]);
                }
                if let Some(u) = active(hi) {
                    put(x, nc + t, -p.h_act[row + m * a * (lo + m * u)]);
                }
            }
        }
    });
}

/// `y = H x` over `k` columns, H whole on the card.
pub fn square_product(
    gpu: &GpuResources,
    h: &impl DeviceSlice<f64>,
    n: usize,
    k: usize,
    x: &Part<'_, f64>,
    y: &mut PartMut<'_, f64>,
) -> Status {
    let (ni, ki) = (as_i32(n)?, as_i32(k)?);
    gpu.gemm(OP_N, OP_N, ni, ki, ni, 1.0, h, ni, x, ni, 0.0, y, ni)
}

/// H's lower triangle cut at every `width` columns into trapezoids, each
/// its columns from the first's diagonal down.
pub struct Trapezoids {
    pub n: usize,
    pub width: usize,
}

impl Trapezoids {
    /// At most `bytes` a trapezoid.
    pub fn within(n: usize, bytes: usize) -> Trapezoids {
        let width = (bytes / (8 * n)).clamp(1, n);
        Trapezoids { n, width }
    }
    /// Each one's first column, its rows and its columns.
    pub fn cuts(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.n)
            .step_by(self.width)
            .map(|c| (c, self.n - c, self.width.min(self.n - c)))
    }
    /// Every one's doubles.
    pub fn len(&self) -> usize {
        self.cuts().map(|(_, rows, cols)| rows * cols).sum()
    }
}

/// H's trapezoids from the card into `slabs`, through `ring`.
pub fn keep(
    gpu: &GpuResources,
    cut: &Trapezoids,
    h: &Part<'_, f64>,
    slabs: &mut [Option<PinnedScratch<'_, f64>>],
    ring: &mut PartMut<'_, f64>,
) -> Status {
    for ((c, rows, cols), slab) in cut.cuts().zip(slabs) {
        let at = c + cut.n * c;
        gpu.stream().copy_2d(
            ring,
            as_i32(rows)?,
            &part(h, at, cut.n * (cols - 1) + rows),
            as_i32(cut.n)?,
            as_i32(rows)?,
            as_i32(cols)?,
        )?;
        let end = slab
            .take()
            .ok_or_else(|| Error::numerical("a slab is out"))?;
        *slab = Some(turn_read!(
            gpu.stream().download(end, &part(ring, 0, rows * cols))?
        )?);
    }
    Ok(())
}

/// `y = H x` over `k` columns from the host's trapezoids, one at a time:
/// each one's columns, then its rows below its square as H's columns.
pub fn trapezoid_product(
    gpu: &GpuResources,
    cut: &Trapezoids,
    slabs: &mut [Option<PinnedScratch<'_, f64>>],
    ring: &mut PartMut<'_, f64>,
    k: usize,
    x: &Part<'_, f64>,
    y: &mut PartMut<'_, f64>,
) -> Status {
    let (n, ni, ki) = (cut.n, as_i32(cut.n)?, as_i32(k)?);
    gpu.stream().zero(y)?;
    for ((c, rows, cols), slab) in cut.cuts().zip(slabs) {
        let end = slab
            .take()
            .ok_or_else(|| Error::numerical("a slab is out"))?;
        let to = &mut part_mut(ring, 0, rows * cols);
        *slab = Some(turn_read!(gpu.stream().upload(to, end)?)?);
        let (ri, wi) = (as_i32(rows)?, as_i32(cols)?);
        let span = |from: usize| n * k - from;
        gpu.gemm(
            OP_N,
            OP_N,
            ri,
            ki,
            wi,
            1.0,
            &*ring,
            ri,
            &part(x, c, span(c)),
            ni,
            1.0,
            &mut part_mut(y, c, span(c)),
            ni,
        )?;
        let below = rows - cols;
        if below > 0 {
            gpu.gemm(
                OP_T,
                OP_N,
                wi,
                ki,
                as_i32(below)?,
                1.0,
                &part(ring, cols, rows * cols - cols),
                ri,
                &part(x, c + cols, span(c + cols)),
                ni,
                1.0,
                &mut part_mut(y, c, span(c)),
                ni,
            )?;
        }
    }
    Ok(())
}

/// The two-electron part again on the host, dense, from the triangle
/// `EriManager::orbital_hessian` builds at `n_occ` occupied orbitals, the
/// core and the active, and `n_mo − n_core` virtual ones, the active again
/// and the virtuals: row `(r, i)` at `i + n_occ r`. A small molecule's.
pub fn from_triangle(s: &Sizes, pairs: &Pairs, gamma: &[f64], store: &[f64]) -> Vec<f64> {
    let Sizes { m, nc, a, .. } = *s;
    let (o, n) = (s.occ(), s.pairs());
    let l = |r: usize, i: usize, s: usize, j: usize| {
        let (x, y) = (i + o * (r - nc), j + o * (s - nc));
        let (x, y) = (x.max(y), x.min(y));
        store[x * (x + 1) / 2 + y]
    };
    // γ on a rotating row: its active orbitals' mix, none for a virtual.
    let mixed = |r: usize, f: &dyn Fn(usize) -> f64| -> f64 {
        if r >= o {
            return 0.0;
        }
        (0..a).map(|u| gamma[(r - nc) + a * u] * f(nc + u)).sum()
    };
    let mut out = vec![0.0; n * n];
    for c in 0..m {
        for r in c + 1..m {
            let Some(x) = pairs.position(r, c) else {
                continue;
            };
            for d in 0..m {
                for w in d + 1..m {
                    let Some(y) = pairs.position(w, d) else {
                        continue;
                    };
                    out[x + n * y] = match (c < nc, d < nc) {
                        (true, true) => {
                            4.0 * l(r, c, w, d)
                                - 2.0 * mixed(r, &|u| l(u, c, w, d))
                                - 2.0 * mixed(w, &|u| l(r, c, u, d))
                        }
                        (true, false) => 2.0 * mixed(d, &|u| l(r, c, w, u)),
                        (false, true) => 2.0 * mixed(c, &|u| l(w, d, r, u)),
                        (false, false) => 0.0,
                    };
                }
            }
        }
    }
    out
}
