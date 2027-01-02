//! Srsi's second-order walk over several directions at once: the tangent of
//! a ket's bars, its bras beside it, in closed form on the card.
//!
//! `pc_walk.md` has the equations. A batch is `n_b` of the virtuals r. Rows
//! are laid `[r][i][s]`, the exchange rows' gemms `[s][i][r]`, and every
//! elementwise product is a `dgmm` of a one-row matrix.

use std::cell::Cell;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::PinnedBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, RIGHT, part, part_mut,
    split_at_mut, wwr_blas_operation,
};
use fb_mrpt::inputs::EnergyInputs;
use fb_mrpt::integrals::{Counts, MoBlocks};
use fb_recipes::einsum::{Block, permute};

/// One state's inputs and its bras' entries, or their tangents.
pub struct Side<'a> {
    pub blocks: MoBlocks<Part<'a, f64>>,
    pub ket: EnergyInputs<'a>,
    pub bras: Vec<EnergyInputs<'a>>,
}

/// The base walk: the weights W̄_JJ and W̄_IJ, U (`d × m` column-major), λ
/// and M (`m × m` column-major).
pub struct Base<'a> {
    pub weight: f64,
    pub bras: &'a [f64],
    pub u: &'a [f64],
    pub lambda: &'a [f64],
    pub m: &'a [f64],
}

/// A direction's bars but Λ̇'s, each laid as today's.
#[derive(Clone, Default)]
pub struct Small {
    pub h1e: Vec<f64>,
    pub h2e: Vec<f64>,
    pub dm1: Vec<f64>,
    pub dm2: Vec<f64>,
    /// Each bra's transition dm1's.
    pub pairs: Vec<Vec<f64>>,
    pub e_core: Vec<f64>,
    pub e_virt: Vec<f64>,
}

/// The BLAS with its launches and double-precision operations counted.
pub struct Counted<'a> {
    pub gpu: &'a GpuResources,
    pub launches: Cell<usize>,
    pub flops: Cell<f64>,
    /// Bytes up and down.
    pub moved: Cell<usize>,
}

fn int(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::config(format!("{n} is past the BLAS's 32 bits")))
}

impl<'a> Counted<'a> {
    pub fn new(gpu: &'a GpuResources) -> Self {
        Counted {
            gpu,
            launches: Cell::new(0),
            flops: Cell::new(0.0),
            moved: Cell::new(0),
        }
    }

    fn count(&self, flops: f64) {
        self.launches.set(self.launches.get() + 1);
        self.flops.set(self.flops.get() + flops);
    }

    /// `C = α op(A) op(B) + β C`, every matrix dense: C `m × n`.
    fn gemm(
        &self,
        (op_a, op_b): (wwr_blas_operation, wwr_blas_operation),
        [m, n, k]: [usize; 3],
        alpha: f64,
        (a, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        beta: f64,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        self.count(2.0 * (m * n * k) as f64);
        let (la, lb) = (
            if op_a == OP_N { m } else { k },
            if op_b == OP_N { k } else { n },
        );
        self.gpu.gemm(
            op_a,
            op_b,
            int(m)?,
            int(n)?,
            int(k)?,
            alpha,
            a,
            int(la)?,
            b,
            int(lb)?,
            beta,
            c,
            int(m)?,
        )
    }

    /// `C = A diag(x)`, A dense `m × n`.
    fn scaled(
        &self,
        [m, n]: [usize; 2],
        a: &impl DeviceSlice<f64>,
        x: &impl DeviceSlice<f64>,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        self.count((m * n) as f64);
        let (mi, ni) = (int(m)?, int(n)?);
        self.gpu.dgmm(RIGHT, mi, ni, a, mi, x, c, mi)
    }

    fn permute(
        &self,
        (from, of): (&impl DeviceSlice<f64>, &Block),
        (to, as_): (&mut impl DeviceSliceMut<f64>, &Block),
        beta: f64,
    ) -> Status {
        self.count(0.0);
        permute(self.gpu, 1.0, (from, of), beta, (to, as_))
    }

    fn up(
        &self,
        host: &mut Option<PinnedBuf<f64>>,
        to: &mut impl DeviceSliceMut<f64>,
        fill: impl FnOnce(&mut [f64]),
    ) -> Status {
        let mut end = host.take().expect("the host end is home");
        self.moved.set(self.moved.get() + 8 * to.len());
        fill(&mut end[..to.len()]);
        *host = Some(self.gpu.stream().upload(to, end)?.sync()?);
        Ok(())
    }

    fn down(
        &self,
        host: &mut Option<PinnedBuf<f64>>,
        from: &impl DeviceSlice<f64>,
    ) -> Result<Vec<f64>> {
        let end = host.take().expect("the host end is home");
        self.moved.set(self.moved.get() + 8 * from.len());
        let end = self.gpu.stream().download(end, from)?.sync()?;
        let out = end[..from.len()].to_vec();
        *host = Some(end);
        Ok(out)
    }
}

/// The active arrays Srsi's S and K are built from, on the host.
struct Active {
    h1e: Vec<f64>,
    h2e: Vec<f64>,
    dm1: Vec<f64>,
    dm2: Vec<f64>,
    bras: Vec<Vec<f64>>,
}

impl Active {
    fn down(on: &Counted<'_>, host: &mut Option<PinnedBuf<f64>>, of: &Side<'_>) -> Result<Self> {
        Ok(Active {
            h1e: on.down(host, &of.ket.h1e)?,
            h2e: on.down(host, &of.ket.h2e)?,
            dm1: on.down(host, &of.ket.dm1)?,
            dm2: on.down(host, &of.ket.dm2)?,
            bras: (of.bras.iter())
                .map(|b| on.down(host, &b.dm1))
                .collect::<Result<_>>()?,
        })
    }
}

/// `(A + Aᵀ) / 2`.
fn symmetrized(n: usize, a: &[f64]) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect()
}

/// K27 over the integrals of `h` and the RDMs of `g`, onto `k`:
/// `fb_mrpt::intermediates`' three rows.
fn k27(n: usize, h: &Active, g: &Active, k: &mut [f64]) {
    for p in 0..n {
        for a in 0..n {
            let mut x = 0.0;
            for i in 0..n {
                x -= h.h1e[a * n + i] * g.dm1[p * n + i];
                for j in 0..n {
                    x += h.h2e[((i * n + a) * n + j) * n + i] * g.dm1[p * n + j];
                    for l in 0..n {
                        x -= h.h2e[((i * n + a) * n + j) * n + l]
                            * g.dm2[((p * n + l) * n + i) * n + j];
                    }
                }
            }
            k[p * n + a] += x;
        }
    }
}

/// [`k27`]'s adjoint for the bar `k`, each bar over `x`'s other operand.
fn k27_back(n: usize, k: &[f64], x: &Active, to: &mut Small) {
    for p in 0..n {
        for a in 0..n {
            let k = k[p * n + a];
            for i in 0..n {
                to.h1e[a * n + i] -= k * x.dm1[p * n + i];
                to.dm1[p * n + i] -= k * x.h1e[a * n + i];
                for j in 0..n {
                    let at = ((i * n + a) * n + j) * n + i;
                    to.h2e[at] += k * x.dm1[p * n + j];
                    to.dm1[p * n + j] += k * x.h2e[at];
                    for l in 0..n {
                        let (h, g) = (((i * n + a) * n + j) * n + l, ((p * n + l) * n + i) * n + j);
                        to.h2e[h] -= k * x.dm2[g];
                        to.dm2[g] -= k * x.h2e[h];
                    }
                }
            }
        }
    }
}

/// `Uᵀ A U`, `m × m`, A symmetric.
fn sandwich(n: usize, m: usize, u: &[f64], a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for k in 0..m {
        for l in 0..m {
            for p in 0..n {
                for q in 0..n {
                    out[k + m * l] += u[p + n * k] * a[p * n + q] * u[q + n * l];
                }
            }
        }
    }
    out
}

/// `(U A Uᵀ)` symmetrized, A `m × m` column-major.
fn spread(n: usize, m: usize, u: &[f64], a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            for k in 0..m {
                for l in 0..m {
                    out[p + n * q] += u[p + n * k] * a[k + m * l] * u[q + n * l];
                }
            }
        }
    }
    symmetrized(n, &out)
}

/// What a batch reads, `d × m` each, row-major, in one upload: T, each
/// bra's T_I, −Σ_I W̄_IJ T_I, then K̇′ and Ṡ′ (zero at the point).
fn small_in(n: usize, m: usize, base: &Base<'_>, x: &Active, primes: [&[f64]; 2]) -> Vec<f64> {
    let times = |s: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        let mut t = vec![0.0; n * m];
        for p in 0..n {
            for k in 0..m {
                t[p * m + k] = (0..n).map(|q| s(p, q) * base.u[q + n * k]).sum();
            }
        }
        t
    };
    let s = symmetrized(n, &x.dm1);
    let mut out = times(&|p, q| s[p * n + q]);
    let mut joined = vec![0.0; n * m];
    for (g, &w) in x.bras.iter().zip(base.bras) {
        let t = times(&|p, q| g[q * n + p]);
        joined.iter_mut().zip(&t).for_each(|(j, t)| *j -= w * t);
        out.extend(t);
    }
    out.extend(joined);
    out.extend_from_slice(primes[0]);
    out.extend_from_slice(primes[1]);
    out
}

/// The walk's extents.
#[derive(Clone, Copy)]
struct Shape {
    q: usize,
    nc: usize,
    d: usize,
    nv: usize,
    m: usize,
    bras: usize,
    /// The rows' sets: the ket's own, its exchange, each bra's.
    sets: usize,
}

impl Shape {
    fn of(c: &Counts, m: usize, bras: usize) -> Self {
        Shape {
            q: c.aux,
            nc: c.core,
            d: c.act,
            nv: c.virt,
            m,
            bras,
            sets: 2 + bras,
        }
    }

    fn small(&self) -> usize {
        (2 + self.bras) * self.d * self.m + 2 * self.m * self.m
    }

    /// A direction's sums: T̄̇ and the bras', Ṁ, Ṁ_Δ, and the orbital
    /// energies' by r and by (i, s, k).
    fn sums(&self) -> usize {
        2 * self.d * self.m + 2 * self.m * self.m + self.nv + self.nc * self.nv * self.m
    }

    /// B̄_vc then B̄_va.
    fn blocks(&self) -> usize {
        self.q * self.nv * (self.nc + self.d)
    }

    fn lens(&self, nb: usize) -> [usize; 12] {
        let t = nb * self.nc * self.nv;
        let (v, n, s) = (t * self.d, t * self.m, self.sets);
        [
            2 * v,               // the slabs and the exchange's
            s * n,               // g
            s * n,               // Δ g
            s * n,               // 1 / (λ + Δ)
            s * t,               // Δ
            5 * n,               // w, a, ȳ; Δ a; a on the exchange's rows
            2 * v,               // the slabs' bars
            2 * v,               // a direction's slabs, then their bars
            (s.max(3)) * n,      // ẏ, then the moments' operands
            (s + 1) * n + s * t, // ġ; the exchange's raw rows; Δ̇
            4 * n,               // ẇ, ȧ, ȳ̇; ȧ on the exchange's rows
            2 * v,               // the slabs' bars' tangent
        ]
    }
}

/// The device doubles [`walk`] takes for `b` directions at batches of `nb`,
/// and those of them that grow with `b`.
pub fn scratch(c: &Counts, m: usize, bras: usize, b: usize, nb: usize) -> (usize, usize) {
    let s = Shape::of(c, m, bras);
    let each = s.small() + s.sums() + s.blocks();
    let ones = s.nc * s.nv * m + 3 * s.sets;
    (
        s.small() + b * each + ones + s.lens(nb).iter().sum::<usize>(),
        b * each,
    )
}

/// The host end's doubles at batches of `nb`.
pub fn host_len(c: &Counts, m: usize, bras: usize, nb: usize) -> usize {
    let s = Shape::of(c, m, bras);
    (s.sets * nb * s.nc * s.nv * m)
        .max(s.sums())
        .max(c.act.pow(4))
}

/// The tangent of Srsi's bars along each of `dirs`, its ket's at `base`:
/// Λ̇'s added onto `lambdas`, the rest returned. Nothing is dropped by the
/// cut, or it refuses.
pub fn walk(
    on: &Counted<'_>,
    c: &Counts,
    at: &Side<'_>,
    base: &Base<'_>,
    dirs: &[&Side<'_>],
    nb: usize,
    lambdas: &mut [impl DeviceSliceMut<f64>],
    host: &mut Option<PinnedBuf<f64>>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Small>> {
    let (n, m) = (c.act, base.lambda.len());
    if m != n {
        return Err(Error::config(format!(
            "the cut keeps {m} of Srsi's {n} modes: the kept span's rotation is not here"
        )));
    }
    let s = Shape::of(c, m, base.bras.len());
    let stream = on.gpu.stream();
    let point = Active::down(on, host, at)?;
    let dots: Vec<Active> = (dirs.iter())
        .map(|d| Active::down(on, host, d))
        .collect::<Result<_>>()?;

    let each = s.small() + s.sums() + s.blocks();
    let (mut head, mut rest) = split_at_mut(scratch, s.small() + dirs.len() * each);
    let (mut small, mut per) = split_at_mut(&mut head, s.small());
    let (mut ones, mut rest) = split_at_mut(&mut rest, s.nc * s.nv * m);
    let (mut coef, mut batch) = split_at_mut(&mut rest, 3 * s.sets);
    let zero = vec![0.0; m * m];
    let point_in = small_in(n, m, base, &point, [&zero, &zero]);
    on.up(host, &mut small, |x| x.copy_from_slice(&point_in))?;
    on.up(host, &mut ones, |x| x.fill(1.0))?;
    // w = 2g − gˣ, a = W g + Σ W_I g_I, ȳ = −W (4g − gˣ) − 2 Σ W_I g_I.
    on.up(host, &mut coef, |x| {
        x.fill(0.0);
        let (w, rest) = x.split_at_mut(s.sets);
        let (a, y) = rest.split_at_mut(s.sets);
        (w[0], w[1]) = (2.0, -1.0);
        a[0] = base.weight;
        (y[0], y[1]) = (-4.0 * base.weight, base.weight);
        for (b, &wb) in base.bras.iter().enumerate() {
            (a[2 + b], y[2 + b]) = (wb, -2.0 * wb);
        }
    })?;
    stream.zero(&mut per)?;
    for (x, dot) in dots.iter().enumerate() {
        let mut k_dot = vec![0.0; n * n];
        k27(n, dot, &point, &mut k_dot);
        k27(n, &point, dot, &mut k_dot);
        let primes = [
            sandwich(n, m, base.u, &symmetrized(n, &k_dot)),
            sandwich(n, m, base.u, &symmetrized(n, &dot.dm1)),
        ];
        let of = small_in(n, m, base, dot, [&primes[0], &primes[1]]);
        on.up(host, &mut part_mut(&mut per, x * each, s.small()), |x| {
            x.copy_from_slice(&of);
        })?;
    }

    let fixed = Fixed {
        on,
        s,
        at,
        lambda: base.lambda,
        small: part(&small, 0, s.small()),
        ones: part(&ones, 0, s.nc * s.nv * m),
        coef: part(&coef, 0, 3 * s.sets),
    };
    for r0 in (0..s.nv).step_by(nb) {
        let run = (r0, nb.min(s.nv - r0));
        let (mut shared, mut own) = split_at_mut(&mut batch, s.lens(run.1)[..7].iter().sum());
        fixed.shared(run, &mut shared, &mut own, host)?;
        for (x, dir) in dirs.iter().enumerate() {
            let mut per = part_mut(&mut per, x * each, each);
            fixed.direction(run, dir, &shared, &mut own, &mut per, host)?;
        }
    }

    let mo = s.nc + s.d + s.nv;
    let whole = [mo, mo, s.q];
    let mut out = Vec::new();
    for (x, (dot, lambda)) in dots.iter().zip(lambdas.iter_mut()).enumerate() {
        let per = part(&per, x * each, each);
        let sums = on.down(host, &part(&per, s.small(), s.sums()))?;
        let vc = part(&per, s.small() + s.sums(), s.q * s.nv * s.nc);
        let va = part(&per, s.small() + s.sums() + vc.len(), s.q * s.nv * s.d);
        let to = Block::of(&whole, &[0, s.nc + s.d, 0], &[s.nc, s.nv, s.q]).permuted(&[1, 0, 2]);
        on.permute((&vc, &Block::whole(&[s.nv, s.nc, s.q])), (lambda, &to), 1.0)?;
        let to = Block::of(&whole, &[s.nc + s.d, s.nc, 0], &[s.nv, s.d, s.q]);
        on.permute((&va, &Block::whole(&[s.nv, s.d, s.q])), (lambda, &to), 1.0)?;
        out.push(finish(&s, base, &point, dot, &sums));
    }
    Ok(out)
}

/// A direction's small bars from its sums.
fn finish(s: &Shape, base: &Base<'_>, point: &Active, dot: &Active, sums: &[f64]) -> Small {
    let (n, m, u) = (s.d, s.m, base.u);
    let (t_bar, rest) = sums.split_at(n * m);
    let (q_bar, rest) = rest.split_at(n * m);
    let (m_dot, rest) = rest.split_at(m * m);
    let (m_delta, rest) = rest.split_at(m * m);
    let (by_r, by_is) = rest.split_at(s.nv);
    // `X̄ Uᵀ`, element (p, q) at `p + n q`.
    let onto = |x: &[f64]| -> Vec<f64> {
        (0..n * n)
            .map(|at| {
                let (p, q) = (at % n, at / n);
                (0..m).map(|k| x[p * m + k] * u[q + n * k]).sum()
            })
            .collect()
    };
    let mut out = Small {
        h1e: vec![0.0; n * n],
        h2e: vec![0.0; n.pow(4)],
        dm1: symmetrized(n, &onto(t_bar)),
        dm2: vec![0.0; n.pow(4)],
        pairs: Vec::new(),
        e_core: vec![0.0; s.nc],
        e_virt: by_r.to_vec(),
    };
    for (to, v) in out.dm1.iter_mut().zip(spread(n, m, u, m_delta)) {
        *to += v;
    }
    k27_back(n, &spread(n, m, u, m_dot), point, &mut out);
    k27_back(n, &spread(n, m, u, base.m), dot, &mut out);
    let pair = onto(q_bar);
    out.pairs = (base.bras.iter())
        .map(|w| pair.iter().map(|x| -w * x).collect())
        .collect();
    for (t, row) in by_is.chunks(m).enumerate() {
        let x: f64 = row.iter().sum();
        out.e_core[t / s.nv] -= x;
        out.e_virt[t % s.nv] += x;
    }
    out
}

/// What every batch reads.
struct Fixed<'a, 's> {
    on: &'a Counted<'a>,
    s: Shape,
    at: &'a Side<'a>,
    lambda: &'a [f64],
    small: Part<'s, f64>,
    ones: Part<'s, f64>,
    coef: Part<'s, f64>,
}

/// [`small_in`]'s `k`-th `d × m` matrix.
fn t_of<'x>(s: &Shape, of: &'x impl DeviceSlice<f64>, k: usize) -> Part<'x, f64> {
    part(of, k * s.d * s.m, s.d * s.m)
}

impl Fixed<'_, '_> {
    /// B_vc's and B_va's rows of the batch.
    fn rows<'x>(
        &self,
        (r0, nb): (usize, usize),
        b: &'x MoBlocks<Part<'_, f64>>,
    ) -> [Part<'x, f64>; 2] {
        let s = &self.s;
        let (c, a) = (s.nc * s.q, s.d * s.q);
        [part(&b.vc, r0 * c, nb * c), part(&b.va, r0 * a, nb * a)]
    }

    /// The exchange's rows `[s][i][r]` as `[r][i][s]`.
    fn turned(&self, nb: usize) -> [Block; 2] {
        let s = &self.s;
        [
            Block::whole(&[s.nv, s.nc, nb, s.m]).permuted(&[2, 1, 0, 3]),
            Block::whole(&[nb, s.nc, s.nv, s.m]),
        ]
    }

    /// The batch at the point, which no direction moves: the slabs, g and
    /// its combinations, Δ, and the slabs' bars.
    fn shared(
        &self,
        run: (usize, usize),
        shared: &mut PartMut<'_, f64>,
        spare: &mut PartMut<'_, f64>,
        host: &mut Option<PinnedBuf<f64>>,
    ) -> Status {
        let (on, s) = (self.on, &self.s);
        let (r0, nb) = run;
        let (nc, nv, d, m, q) = (s.nc, s.nv, s.d, s.m, s.q);
        let t = nb * nc * nv;
        let (v, n) = (t * d, t * m);
        let l = s.lens(nb);
        let (mut slabs, mut rest) = split_at_mut(shared, l[0]);
        let (mut g, mut rest) = split_at_mut(&mut rest, l[1]);
        let (mut gd, mut rest) = split_at_mut(&mut rest, l[2]);
        let (mut inverse, mut rest) = split_at_mut(&mut rest, l[3]);
        let (mut delta, mut rest) = split_at_mut(&mut rest, l[4]);
        let (mut comb, mut bars) = split_at_mut(&mut rest, l[5]);
        let (mut y, mut rest) = split_at_mut(spare, s.sets * n);
        let mut raw = part_mut(&mut rest, 0, n);

        let of = |t: usize| {
            let (r, i, v) = (t / (nc * nv), (t / nv) % nc, t % nv);
            let e = &self.at.ket;
            e.e_virt[r0 + r] + e.e_virt[v] - e.e_core[i]
        };
        on.up(host, &mut delta, |x| {
            x.iter_mut().enumerate().for_each(|(k, x)| *x = of(k % t));
        })?;
        on.up(host, &mut inverse, |x| {
            for (k, x) in x[..n].iter_mut().enumerate() {
                *x = 1.0 / (self.lambda[k % m] + of(k / m));
            }
            (1..s.sets).for_each(|k| x.copy_within(..n, k * n));
        })?;

        let [vc, va] = self.rows(run, &self.at.blocks);
        let b = &self.at.blocks;
        {
            let (mut a, mut x) = split_at_mut(&mut slabs, v);
            on.gemm(
                (OP_T, OP_N),
                [nv * d, nb * nc, q],
                1.0,
                (&b.va, &vc),
                0.0,
                &mut a,
            )?;
            on.gemm(
                (OP_T, OP_N),
                [nb * d, nv * nc, q],
                1.0,
                (&va, &b.vc),
                0.0,
                &mut x,
            )?;
        }
        let (a, x) = (part(&slabs, 0, v), part(&slabs, v, v));
        let nn = (OP_N, OP_N);
        for k in 0..s.sets {
            let mut y = part_mut(&mut y, k * n, n);
            if k == 1 {
                on.gemm(
                    nn,
                    [m, t, d],
                    1.0,
                    (&t_of(s, &self.small, 0), &x),
                    0.0,
                    &mut raw,
                )?;
                let [from, to] = self.turned(nb);
                on.permute((&raw, &from), (&mut y, &to), 0.0)?;
            } else {
                let own = t_of(s, &self.small, k.saturating_sub(1));
                on.gemm(nn, [m, t, d], 1.0, (&own, &a), 0.0, &mut y)?;
            }
        }
        on.scaled([1, s.sets * n], &y, &inverse, &mut g)?;
        on.scaled([m, s.sets * t], &g, &delta, &mut gd)?;
        {
            let mut c = part_mut(&mut comb, 0, 3 * n);
            on.gemm(nn, [n, 3, s.sets], 1.0, (&g, &self.coef), 0.0, &mut c)?;
        }
        let (c, mut tail) = split_at_mut(&mut comb, 3 * n);
        let (w, al, yb) = (part(&c, 0, n), part(&c, n, n), part(&c, 2 * n, n));
        let (mut ad, mut ax) = split_at_mut(&mut tail, n);
        on.scaled([m, t], &al, &delta, &mut ad)?;
        let [to, from] = self.turned(nb);
        on.permute((&al, &from), (&mut ax, &to), 0.0)?;
        let (mut a_bar, mut x_bar) = split_at_mut(&mut bars, v);
        let (own, joined) = (t_of(s, &self.small, 0), t_of(s, &self.small, 1 + s.bras));
        let tn = (OP_T, OP_N);
        on.gemm(tn, [d, t, m], 1.0, (&own, &yb), 0.0, &mut a_bar)?;
        on.gemm(tn, [d, t, m], 1.0, (&joined, &w), 1.0, &mut a_bar)?;
        on.gemm(tn, [d, t, m], 1.0, (&own, &ax), 0.0, &mut x_bar)
    }

    /// One direction's share of the batch onto `per`.
    fn direction(
        &self,
        run: (usize, usize),
        dir: &Side<'_>,
        shared: &PartMut<'_, f64>,
        own: &mut PartMut<'_, f64>,
        per: &mut PartMut<'_, f64>,
        host: &mut Option<PinnedBuf<f64>>,
    ) -> Status {
        let (on, s) = (self.on, &self.s);
        let (r0, nb) = run;
        let (nc, nv, d, m, q) = (s.nc, s.nv, s.d, s.m, s.q);
        let t = nb * nc * nv;
        let (v, n) = (t * d, t * m);
        let l = s.lens(nb);
        let from = |k: usize| l[..k].iter().sum::<usize>();
        let (a, x) = (part(shared, 0, v), part(shared, v, v));
        let (g, gd) = (part(shared, from(1), l[1]), part(shared, from(2), l[2]));
        let inverse = part(shared, from(3), l[3]);
        let delta = part(shared, from(4), t);
        let comb = |k: usize| part(shared, from(5) + k * n, n);
        let (w, al, yb, ad, ax) = (comb(0), comb(1), comb(2), comb(3), comb(4));
        let (a_bar, x_bar) = (part(shared, from(6), v), part(shared, from(6) + v, v));

        let (mut slabs, mut rest) = split_at_mut(own, l[7]);
        let (mut y, mut rest) = split_at_mut(&mut rest, l[8]);
        let (mut gs, mut rest) = split_at_mut(&mut rest, l[9]);
        let (mut comb_dot, mut rest) = split_at_mut(&mut rest, l[10]);
        let mut bars = part_mut(&mut rest, 0, l[11]);
        let (small, mut rest) = split_at_mut(per, s.small());
        let (mut sums, mut blocks) = split_at_mut(&mut rest, s.sums());
        let dot = |k: usize| t_of(s, &small, k);
        let at = |k: usize| t_of(s, &self.small, k);
        let primes = (2 + s.bras) * d * m;
        let (kp, sp) = (
            part(&small, primes, m * m),
            part(&small, primes + m * m, m * m),
        );
        let (nn, tn, nt) = ((OP_N, OP_N), (OP_T, OP_N), (OP_N, OP_T));

        // The slabs' tangents.
        let (b, bd) = (&self.at.blocks, &dir.blocks);
        let ([vc, va], [vcd, vad]) = (self.rows(run, b), self.rows(run, bd));
        {
            let (mut ad, mut xd) = split_at_mut(&mut slabs, v);
            let of = [nv * d, nb * nc, q];
            on.gemm(tn, of, 1.0, (&b.va, &vcd), 0.0, &mut ad)?;
            on.gemm(tn, of, 1.0, (&bd.va, &vc), 1.0, &mut ad)?;
            let of = [nb * d, nv * nc, q];
            on.gemm(tn, of, 1.0, (&va, &bd.vc), 0.0, &mut xd)?;
            on.gemm(tn, of, 1.0, (&vad, &b.vc), 1.0, &mut xd)?;
        }
        let (a_dot, x_dot) = (part(&slabs, 0, v), part(&slabs, v, v));

        // ġ = (ẏ − K̇′ g − Ṡ′ Δ g − Δ̇ g) / (λ + Δ).
        let (mut g_dot, mut rest) = split_at_mut(&mut gs, s.sets * n);
        let (mut raw, mut delta_dot) = split_at_mut(&mut rest, n);
        let e = &dir.ket;
        on.up(host, &mut delta_dot, |x| {
            for (k, x) in x.iter_mut().enumerate() {
                let t = k % t;
                let (r, i, v) = (t / (nc * nv), (t / nv) % nc, t % nv);
                *x = e.e_virt[r0 + r] + e.e_virt[v] - e.e_core[i];
            }
        })?;
        for k in 0..s.sets {
            let mut y = part_mut(&mut y, k * n, n);
            if k == 1 {
                on.gemm(nn, [m, t, d], 1.0, (&at(0), &x_dot), 0.0, &mut raw)?;
                on.gemm(nn, [m, t, d], 1.0, (&dot(0), &x), 1.0, &mut raw)?;
                let [from, to] = self.turned(nb);
                on.permute((&raw, &from), (&mut y, &to), 0.0)?;
            } else {
                let k = k.saturating_sub(1);
                on.gemm(nn, [m, t, d], 1.0, (&at(k), &a_dot), 0.0, &mut y)?;
                on.gemm(nn, [m, t, d], 1.0, (&dot(k), &a), 1.0, &mut y)?;
            }
        }
        {
            let mut y = part_mut(&mut y, 0, s.sets * n);
            on.scaled([m, s.sets * t], &g, &delta_dot, &mut g_dot)?;
            on.count(2.0 * y.len() as f64);
            fb_recipes::axpy(on.gpu, -1.0, &g_dot, &mut y)?;
            on.gemm(nn, [m, s.sets * t, m], -1.0, (&kp, &g), 1.0, &mut y)?;
            on.gemm(nn, [m, s.sets * t, m], -1.0, (&sp, &gd), 1.0, &mut y)?;
            on.scaled([1, s.sets * n], &y, &inverse, &mut g_dot)?;
        }
        let (mut c, mut ax_dot) = split_at_mut(&mut comb_dot, 3 * n);
        on.gemm(nn, [n, 3, s.sets], 1.0, (&g_dot, &self.coef), 0.0, &mut c)?;
        let (wd, ald, ybd) = (part(&c, 0, n), part(&c, n, n), part(&c, 2 * n, n));
        let [to, from_] = self.turned(nb);
        on.permute((&ald, &from_), (&mut ax_dot, &to), 0.0)?;

        // Ṁ, Ṁ_Δ, and ȧ·w + a·(ẇ + Ṡ′ w) a row.
        let (mut t_bar, mut rest) = split_at_mut(&mut sums, d * m);
        let (mut q_bar, mut rest) = split_at_mut(&mut rest, d * m);
        let (mut m_dot, mut rest) = split_at_mut(&mut rest, m * m);
        let (mut md_dot, mut rest) = split_at_mut(&mut rest, m * m);
        let (mut by_r, mut by_is) = split_at_mut(&mut rest, nv);
        let (mut one, mut rest) = split_at_mut(&mut y, n);
        let (mut two, mut three) = split_at_mut(&mut rest, n);
        let mut three = part_mut(&mut three, 0, n);
        let mm = [m, m, t];
        on.gemm(nt, mm, 1.0, (&ald, &w), 1.0, &mut m_dot)?;
        on.gemm(nt, mm, 1.0, (&al, &wd), 1.0, &mut m_dot)?;
        on.scaled([m, t], &ald, &delta, &mut one)?;
        on.scaled([m, t], &al, &part(&delta_dot, 0, t), &mut two)?;
        on.gemm(nt, mm, 1.0, (&one, &w), 1.0, &mut md_dot)?;
        on.gemm(nt, mm, 1.0, (&two, &w), 1.0, &mut md_dot)?;
        on.gemm(nt, mm, 1.0, (&ad, &wd), 1.0, &mut md_dot)?;
        on.scaled([1, n], &ald, &w, &mut one)?;
        on.gpu.stream().copy_device(&mut two, &wd)?;
        on.gemm(nn, [m, t, m], 1.0, (&sp, &w), 1.0, &mut two)?;
        on.scaled([1, n], &al, &two, &mut three)?;
        let line = nc * nv * m;
        let mut by_r = part_mut(&mut by_r, r0, nb);
        let some = part(&self.ones, 0, nb);
        for h in [&one, &three] {
            on.gemm(nn, [1, nb, line], 1.0, (&self.ones, h), 1.0, &mut by_r)?;
            on.gemm(nn, [line, 1, nb], 1.0, (h, &some), 1.0, &mut by_is)?;
        }

        // T̄'s tangent and the bras', then the slabs' bars'.
        let of = [m, d, t];
        let axd = &ax_dot;
        on.gemm(nt, of, 1.0, (&yb, &a_dot), 1.0, &mut t_bar)?;
        on.gemm(nt, of, 1.0, (&ybd, &a), 1.0, &mut t_bar)?;
        on.gemm(nt, of, 1.0, (&ax, &x_dot), 1.0, &mut t_bar)?;
        on.gemm(nt, of, 1.0, (axd, &x), 1.0, &mut t_bar)?;
        on.gemm(nt, of, 1.0, (&w, &a_dot), 1.0, &mut q_bar)?;
        on.gemm(nt, of, 1.0, (&wd, &a), 1.0, &mut q_bar)?;
        let (mut a_bar_dot, mut x_bar_dot) = split_at_mut(&mut bars, v);
        let (of, j) = ([d, t, m], 1 + s.bras);
        on.gemm(tn, of, 1.0, (&at(0), &ybd), 0.0, &mut a_bar_dot)?;
        on.gemm(tn, of, 1.0, (&dot(0), &yb), 1.0, &mut a_bar_dot)?;
        on.gemm(tn, of, 1.0, (&at(j), &wd), 1.0, &mut a_bar_dot)?;
        on.gemm(tn, of, 1.0, (&dot(j), &w), 1.0, &mut a_bar_dot)?;
        on.gemm(tn, of, 1.0, (&at(0), axd), 0.0, &mut x_bar_dot)?;
        on.gemm(tn, of, 1.0, (&dot(0), &ax), 1.0, &mut x_bar_dot)?;

        // Onto B's bars.
        let (mut vc_bar, mut va_bar) = split_at_mut(&mut blocks, q * nv * nc);
        let to = (&mut vc_bar, &mut va_bar);
        self.onto_blocks(run, (&a_bar_dot, &x_bar_dot), b, [vc, va], to)?;
        self.onto_blocks(
            run,
            (&a_bar, &x_bar),
            bd,
            [vcd, vad],
            (&mut vc_bar, &mut va_bar),
        )
    }

    /// The slabs' bars `ab` and `xb` over `b`, whose batch's rows are
    /// `vc` and `va`, onto the blocks' bars.
    fn onto_blocks(
        &self,
        (r0, nb): (usize, usize),
        (ab, xb): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        b: &MoBlocks<Part<'_, f64>>,
        [vc, va]: [Part<'_, f64>; 2],
        (vc_bar, va_bar): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    ) -> Status {
        let (on, s) = (self.on, &self.s);
        let (nc, nv, d, q) = (s.nc, s.nv, s.d, s.q);
        let (nn, nt) = ((OP_N, OP_N), (OP_N, OP_T));
        let mut vc_run = part_mut(vc_bar, r0 * nc * q, nb * nc * q);
        on.gemm(nn, [q, nb * nc, nv * d], 1.0, (&b.va, ab), 1.0, &mut vc_run)?;
        on.gemm(nn, [q, nv * nc, nb * d], 1.0, (&va, xb), 1.0, vc_bar)?;
        let mut va_run = part_mut(va_bar, r0 * d * q, nb * d * q);
        on.gemm(nt, [q, nb * d, nv * nc], 1.0, (&b.vc, xb), 1.0, &mut va_run)?;
        on.gemm(nt, [q, nv * d, nb * nc], 1.0, (&vc, ab), 1.0, va_bar)
    }
}
