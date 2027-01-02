//! A right sigma `σ = A R` of one column at either precision, over the
//! guard's gemm alone (`docs/eom_ccsd.md`, "The right sigma").
//!
//! Every quantity of the converged amplitudes alone is formed once in fp64
//! ([`Fixed::form`]) and cast to `T`; a sigma ([`Right::apply`]) takes R
//! from fp64, works in `T`, and leaves σ in fp64. Nothing else is held or
//! formed a second time, so a term of R1 is R1 against an integral already
//! contracted with t2.
//!
//! Layouts are written as comments do in BLAS's order, the fastest index
//! first: `[Q, c, a]` is `Q + q (c + v a)`. R and σ are the amplitudes'
//! `[R2, R1]`, `R_ij^ab` at `[b, a, j, i]` and `R_i^a` at `[a, i]`. The
//! same doubles are also held by pairs, `p`: `R_ij^ab` at `[b j, a i]`, and
//! crossed, `x`: at `[a j, b i]`. Each is a symmetric matrix, by the pair
//! symmetry, and no gemm then needs a permuted operand.

#![allow(clippy::too_many_arguments, reason = "the BLAS signatures")]

use std::cell::Cell;

use fb_cc::ccsd::iteration::Cut;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    Blas, DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, part, part_mut,
};
use fb_recipes::cast;
use fb_recipes::einsum::{Block, permute};

use crate::dressed::Dressed;

/// The two precisions.
pub trait Real: Blas + fb_core_gpu::budget::Plain {
    fn of(x: f64) -> Self;
    fn down(
        gpu: &GpuResources,
        from: &impl DeviceSlice<f64>,
        to: &mut impl DeviceSliceMut<Self>,
    ) -> Status;
    fn up(
        gpu: &GpuResources,
        from: &impl DeviceSlice<Self>,
        to: &mut impl DeviceSliceMut<f64>,
    ) -> Status;
}

impl Real for f64 {
    fn of(x: f64) -> f64 {
        x
    }
    fn down(
        gpu: &GpuResources,
        from: &impl DeviceSlice<f64>,
        to: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        gpu.stream().copy_device(to, from)
    }
    fn up(
        gpu: &GpuResources,
        from: &impl DeviceSlice<f64>,
        to: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        gpu.stream().copy_device(to, from)
    }
}

impl Real for f32 {
    fn of(x: f64) -> f32 {
        x as f32
    }
    fn down(
        gpu: &GpuResources,
        from: &impl DeviceSlice<f64>,
        to: &mut impl DeviceSliceMut<f32>,
    ) -> Status {
        cast(gpu, from, to)
    }
    fn up(
        gpu: &GpuResources,
        from: &impl DeviceSlice<f32>,
        to: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        cast(gpu, from, to)
    }
}

/// The guard with its gemms' flops counted.
#[derive(Clone, Copy)]
struct Gemm<'a> {
    gpu: &'a GpuResources,
    flops: &'a Cell<f64>,
}

/// An operand: whether it is transposed, its memory and its leading
/// dimension.
type Of<'a, D> = (bool, &'a D, usize);

fn int(x: usize) -> Result<i32> {
    i32::try_from(x).map_err(|_| Error::config("an extent is past an i32"))
}

impl Gemm<'_> {
    /// `c ← alpha op(a) op(b) + beta c`, `(m, n, k)`.
    fn mul<T: Real>(
        &self,
        (m, n, k): (usize, usize, usize),
        alpha: f64,
        a: Of<'_, impl DeviceSlice<T>>,
        b: Of<'_, impl DeviceSlice<T>>,
        beta: f64,
        c: (&mut impl DeviceSliceMut<T>, usize),
    ) -> Status {
        self.flops.set(self.flops.get() + 2.0 * (m * n * k) as f64);
        let op = |t| if t { OP_T } else { OP_N };
        self.gpu.gemm(
            op(a.0),
            op(b.0),
            int(m)?,
            int(n)?,
            int(k)?,
            T::of(alpha),
            a.1,
            int(a.2)?,
            b.1,
            int(b.2)?,
            T::of(beta),
            c.0,
            int(c.1)?,
        )
    }

    /// `batch` of [`mul`](Gemm::mul), the operands `strides` apart.
    fn batch<T: Real>(
        &self,
        (batch, strides): (usize, [usize; 3]),
        (m, n, k): (usize, usize, usize),
        alpha: f64,
        a: Of<'_, impl DeviceSlice<T>>,
        b: Of<'_, impl DeviceSlice<T>>,
        beta: f64,
        c: (&mut impl DeviceSliceMut<T>, usize),
    ) -> Status {
        self.flops
            .set(self.flops.get() + 2.0 * (batch * m * n * k) as f64);
        let op = |t| if t { OP_T } else { OP_N };
        let [sa, sb, sc] = strides.map(|s| s as i64);
        self.gpu.gemm_strided_batched(
            op(a.0),
            op(b.0),
            int(m)?,
            int(n)?,
            int(k)?,
            T::of(alpha),
            a.1,
            int(a.2)?,
            sa,
            b.1,
            int(b.2)?,
            sb,
            T::of(beta),
            c.0,
            int(c.1)?,
            sc,
            int(batch)?,
        )
    }

    /// `y ← alpha aᵀ x + beta y`, a `m × n`.
    fn vec<T: Real>(
        &self,
        transposed: bool,
        (m, n): (usize, usize),
        alpha: f64,
        a: &impl DeviceSlice<T>,
        x: &impl DeviceSlice<T>,
        beta: f64,
        y: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        self.flops.set(self.flops.get() + 2.0 * (m * n) as f64);
        let op = if transposed { OP_T } else { OP_N };
        let (m, n) = (int(m)?, int(n)?);
        self.gpu
            .gemv(op, m, n, T::of(alpha), a, m, x, T::of(beta), y)
    }
}

macro_rules! tenants {
    ($(#[$doc:meta])* $name:ident, $spans:ident, |$q:ident, $o:ident, $v:ident|
     $($(#[$fdoc:meta])* $field:ident: $len:expr),* $(,)?) => {
        $(#[$doc])*
        pub struct $name<'l, T> { $($(#[$fdoc])* $field: DeviceScratch<'l, T>),* }
        pub struct $spans<T> { $($field: Span<T>),* }
        impl<T: Real> $spans<T> {
            pub fn new(cut: &Cut, l: &mut Layout) -> Self {
                let ($q, $o, $v) = (cut.q, cut.o, cut.v);
                Self { $($field: l.span($len)),* }
            }
            pub fn carve<'l>(self, lease: &'l Lease<'_>) -> $name<'l, T> {
                $name { $($field: lease.device(0, self.$field)),* }
            }
        }
        impl<T: Real> $name<'_, T> {
            /// Every element of `from`'s, cast.
            #[allow(dead_code, reason = "the working set is never cast")]
            pub fn cast_from(&mut self, gpu: &GpuResources, from: &$name<'_, f64>) -> Status {
                $(T::down(gpu, &from.$field, &mut self.$field)?;)*
                Ok(())
            }
        }
    };
}

tenants! {
    /// What the amplitudes alone fix.
    Fixed, FixedSpans, |q, o, v|
    /// `B̃_Q,ac` at `[Q, c, a]` and at `[Q, a, c]`.
    vv: q * v * v,
    vv_t: q * v * v,
    /// `B_Q,kc` at `[Q, c, k]` and at `[Q, k, c]`.
    ov: q * o * v,
    ov_t: q * o * v,
    /// `B̃_Q,kj` at `[Q, k, j]`.
    oo: q * o * o,
    /// `B̃_Q,bj` at `[Q, b, j]`, and with `Z_Q,jb = Σ_kc u_kj^cb B_Q,kc` added.
    vo: q * o * v,
    vo_z: q * o * v,
    /// `F̃_kc` at `[c, k]`; `F′_bc = F̃_bc − Φ_bc` at `[c, b]`; `F′_kj =
    /// F̃_kj + Φ_kj` at `[k, j]`.
    f_ov: o * v,
    f_vv: v * v,
    f_oo: o * o,
    /// t2 as it is, by pairs and crossed, and u by pairs.
    t: o * o * v * v,
    t_p: o * o * v * v,
    t_x: o * o * v * v,
    u_p: o * o * v * v,
    /// `(kc|ld)` at `[d, c, l, k]`; `(ia|jb)` at `[b j, a i]`; `(ld|kc)` at
    /// `[d, l, k, c]`.
    g: o * o * v * v,
    g_p: o * o * v * v,
    g_s: o * o * v * v,
    /// `W_klij` at `[l, k, j, i]`.
    w: o * o * o * o,
    /// `X_kiac = (ki|ac)~ − Σ_ld t_li^ad (kd|lc)` and `Y_aikc = 2 (ai|kc)~ −
    /// (ki|ac)~ + Σ_ld u_il^ad L_ldkc` at `[c k, a i]`: their last terms
    /// whole, the half that is R2's folded in by the pair symmetry.
    x: o * o * v * v,
    y: o * o * v * v,
    /// `(lj|kc)~` at `[l, k, j, c]`; `(ki|lc)~` at `[c, k, l, i]` and at
    /// `[c, l, k, i]`.
    oo_ov: o * o * o * v,
    ov_oo: o * o * o * v,
    ov_oo_t: o * o * o * v,
    /// `Σ_cd t_ij^cd (kc|bd)~` at `[b, k, j, i]`.
    m: o * o * o * v,
}

tenants! {
    /// A sigma's working set.
    Work, WorkSpans, |q, o, v|
    r1: o * v,
    /// R2 as it is, by pairs, crossed; `u(R)` by pairs, and `u_kl^bd` at
    /// `[d, l, k, b]`.
    r: o * o * v * v,
    r_p: o * o * v * v,
    r_x: o * o * v * v,
    ur_p: o * o * v * v,
    ur_s: o * o * v * v,
    /// The halves of σ2 before P: the ladder's at `[b, a, i, j]`, as it is,
    /// by pairs, crossed, and C2's, which goes half by pairs and crossed.
    lad: o * o * v * v,
    as_is: o * o * v * v,
    pairs: o * o * v * v,
    crossed: o * o * v * v,
    both: o * o * v * v,
    /// `(ki|ac)ˣ` at `[c k, a i]`.
    e: o * o * v * v,
    tile: v * v * v,
    j: q,
    /// `B̃ˣ_Q,ki` at `[Q, k, i]` and at `[Q, i, k]`; `B̃ˣ_Q,ai` at `[Q, a,
    /// i]`; `Σ_b B̃_Q,ab R_l^b` at `[Q, l, a]`; `Zᴿ_Q,id` at `[Q, d, i]`.
    oo_x: q * o * o,
    oo_xt: q * o * o,
    vo_x: q * o * v,
    vr: q * o * v,
    z: q * o * v,
    fx_ov: o * v,
    fx_vv: v * v,
    fx_oo: o * o,
    w: o * o * o * o,
    s1: o * v,
}

/// A rank-four tensor of `dims` in memory, slowest first, with its axes
/// taken in the order of the names `i, j, a, b`.
fn axes(dims: [usize; 4], order: [usize; 4]) -> Block {
    Block::whole(&dims).permuted(&order)
}

/// The doubles' layouts as `X_ij^ab` and as `X_ji^ba` over `(i, j, a, b)`.
struct Orders {
    as_is: [Block; 2],
    swapped: [Block; 2],
    pairs: [Block; 2],
    crossed: [Block; 2],
}

impl Orders {
    fn new(o: usize, v: usize) -> Orders {
        let (whole, paired) = ([o, o, v, v], [o, v, o, v]);
        Orders {
            as_is: [axes(whole, [0, 1, 2, 3]), axes(whole, [1, 0, 3, 2])],
            swapped: [axes(whole, [1, 0, 2, 3]), axes(whole, [0, 1, 3, 2])],
            pairs: [axes(paired, [0, 2, 1, 3]), axes(paired, [2, 0, 3, 1])],
            crossed: [axes(paired, [0, 2, 3, 1]), axes(paired, [2, 0, 1, 3])],
        }
    }
}

/// `u_kl^bd`'s place `[d, l, k, b]`, and `(ld|kc)`'s, over `(k, l, b, d)`.
fn stacked(o: usize, v: usize) -> Block {
    axes([v, o, o, v], [1, 2, 0, 3])
}

/// `(ki|ac)` of an `oo` block `[Q, k, i]` with `B̃_vv`, at `[c k, a i]`.
fn particle_hole<T: Real>(
    on: Gemm<'_>,
    c: &Cut,
    vv: &impl DeviceSlice<T>,
    oo: &impl DeviceSlice<T>,
    e: &mut impl DeviceSliceMut<T>,
) -> Status {
    let (q, o, v) = (c.q, c.o, c.v);
    for i in 0..o {
        let oo_i = part(oo, i * q * o, q * o);
        let mut e_i = part_mut(e, i * o * v * v, o * v * v);
        let strides = (v, [q * v, 0, o * v]);
        on.batch(
            strides,
            (v, o, q),
            1.0,
            (true, vv, q),
            (false, &oo_i, q),
            0.0,
            (&mut e_i, v),
        )?;
    }
    Ok(())
}

impl Fixed<'_, f64> {
    /// Every tenant, from the dressed blocks and t2. `temp` and `more` are
    /// the amplitudes' length, `tile` `v³`; `upload` copies a host array
    /// to the device.
    pub fn form(
        &mut self,
        gpu: &GpuResources,
        c: &Cut,
        d: &Dressed,
        t2: &[f64],
        [temp, more]: [&mut DeviceScratch<'_, f64>; 2],
        tile: &mut DeviceScratch<'_, f64>,
        mut upload: impl FnMut(&[f64], &mut DeviceScratch<'_, f64>) -> Status,
    ) -> Status {
        let flops = Cell::new(0.0);
        let on = Gemm { gpu, flops: &flops };
        let (q, o, v, ov) = (c.q, c.o, c.v, c.o * c.v);
        let orders = Orders::new(o, v);
        let [as_is, _] = orders.as_is;
        for (from, to) in [
            (&d.vv, &mut self.vv),
            (&d.vv_t, &mut self.vv_t),
            (&d.ov, &mut self.ov),
            (&d.ov_t, &mut self.ov_t),
            (&d.oo, &mut self.oo),
            (&d.vo, &mut self.vo),
            (&d.vo, &mut self.vo_z),
            (&d.f_ov, &mut self.f_ov),
        ] {
            upload(from, to)?;
        }
        upload(t2, &mut self.t)?;
        let t = (&self.t, &as_is);
        permute(gpu, 1.0, t, 0.0, (&mut self.t_p, &orders.pairs[0]))?;
        permute(gpu, 1.0, t, 0.0, (&mut self.t_x, &orders.crossed[0]))?;
        permute(gpu, 2.0, t, 0.0, (&mut self.u_p, &orders.pairs[0]))?;
        permute(gpu, -1.0, t, 1.0, (&mut self.u_p, &orders.crossed[0]))?;

        // (ia|jb) at [b j, a i], and its two other layouts.
        let (b_ov, n) = ((true, &self.ov, q), (false, &self.ov, q));
        on.mul((ov, ov, q), 1.0, b_ov, n, 0.0, (&mut self.g_p, ov))?;
        // (kc|ld) over (k, l, c, d), the amplitudes' order.
        let g = (&self.g_p, &orders.pairs[0]);
        permute(gpu, 1.0, g, 0.0, (&mut self.g, &as_is))?;
        // (ld|kc) over (k, l, c, d) at [d, l, k, c].
        permute(gpu, 1.0, g, 0.0, (&mut self.g_s, &stacked(o, v)))?;

        // Z and Φ: Φ_bc = Σ_kld u_kl^bd (ld|kc), Φ_kj = Σ_lcd u_lj^cd (kd|lc).
        let u = (false, &self.u_p, ov);
        on.mul(
            (q, ov, ov),
            1.0,
            (false, &self.ov, q),
            u,
            1.0,
            (&mut self.vo_z, q),
        )?;
        let s = stacked(o, v);
        permute(gpu, 2.0, t, 0.0, (&mut *temp, &s))?;
        // u_kl^bd's second half, −t_kl^db, over (k, l, d, b).
        let exchanged = s.permuted(&[0, 1, 3, 2]);
        permute(gpu, -1.0, t, 1.0, (&mut *temp, &exchanged))?;
        upload(&d.f_vv, &mut self.f_vv)?;
        upload(&d.f_oo, &mut self.f_oo)?;
        let long = o * o * v;
        on.mul(
            (v, v, long),
            -1.0,
            (true, &self.g_s, long),
            (false, &*temp, long),
            1.0,
            (&mut self.f_vv, v),
        )?;
        let long = ov * v;
        on.mul(
            (o, o, long),
            1.0,
            (true, &self.g_p, long),
            (false, &self.u_p, long),
            1.0,
            (&mut self.f_oo, o),
        )?;

        // W: (ki|lj)~ at [l, j, k, i], then Σ_cd t_ij^cd (kc|ld).
        let oo = (false, &self.oo, q);
        let n4 = o * o;
        {
            let mut head = part_mut(temp, 0, n4 * n4);
            on.mul(
                (n4, n4, q),
                1.0,
                (true, &self.oo, q),
                oo,
                0.0,
                (&mut head, n4),
            )?;
        }
        // Over (i, j, k, l).
        let from = axes([o, o, o, o], [0, 2, 1, 3]);
        let to = Block::whole(&[o, o, o, o]);
        permute(gpu, 1.0, (&*temp, &from), 0.0, (&mut self.w, &to))?;
        let vv = v * v;
        on.mul(
            (n4, n4, vv),
            1.0,
            (true, &self.g, vv),
            (false, &self.t, vv),
            1.0,
            (&mut self.w, n4),
        )?;

        // (lj|kc)~ at [l, j, c, k], then over (c, j, k, l).
        let b = (false, &self.ov, q);
        {
            let mut head = part_mut(temp, 0, n4 * ov);
            on.mul(
                (n4, ov, q),
                1.0,
                (true, &self.oo, q),
                b,
                0.0,
                (&mut head, n4),
            )?;
        }
        let from = axes([o, v, o, o], [1, 2, 0, 3]);
        let to = Block::whole(&[v, o, o, o]);
        permute(gpu, 1.0, (&*temp, &from), 0.0, (&mut self.oo_ov, &to))?;
        // The same (ki|lc)~ at [k, i, c, l], over (i, l, k, c).
        let from = axes([o, v, o, o], [2, 0, 3, 1]);
        let to = Block::whole(&[o, o, o, v]);
        permute(gpu, 1.0, (&*temp, &from), 0.0, (&mut self.ov_oo, &to))?;
        let to = to.permuted(&[0, 2, 1, 3]);
        permute(gpu, 1.0, (&*temp, &from), 0.0, (&mut self.ov_oo_t, &to))?;

        // M: for each b, (kc|bd)~ at [d, c, k], then with t at [k, j, i].
        for b in 0..v {
            let b_vv = part(&self.vv, b * q * v, q * v);
            on.mul(
                (v, ov, q),
                1.0,
                (true, &b_vv, q),
                (false, &self.ov, q),
                0.0,
                (&mut *tile, v),
            )?;
            let mut row = part_mut(temp, b * o * n4, o * n4);
            on.mul(
                (o, n4, vv),
                1.0,
                (true, &*tile, vv),
                (false, &self.t, vv),
                0.0,
                (&mut row, o),
            )?;
        }
        let from = axes([v, o, o, o], [1, 2, 3, 0]);
        let to = Block::whole(&[o, o, o, v]);
        permute(gpu, 1.0, (&*temp, &from), 0.0, (&mut self.m, &to))?;

        // X and Y.
        particle_hole(on, c, &self.vv, &self.oo, &mut self.x)?;
        let all = Block::whole(&[c.l2()]);
        permute(gpu, -1.0, (&self.x, &all), 0.0, (&mut self.y, &all))?;
        let vo = (false, &self.vo, q);
        on.mul(
            (ov, ov, q),
            2.0,
            (true, &self.ov, q),
            vo,
            1.0,
            (&mut self.y, ov),
        )?;
        // (kd|lc) at [c k, d l].
        let g = (&self.g_p, &orders.pairs[0]);
        permute(gpu, 1.0, g, 0.0, (&mut *temp, &orders.crossed[0]))?;
        let t_x = (false, &self.t_x, ov);
        on.mul(
            (ov, ov, ov),
            -1.0,
            (false, &*temp, ov),
            t_x,
            1.0,
            (&mut self.x, ov),
        )?;
        // L = 2 (ld|kc) − (kd|lc).
        permute(gpu, 2.0, (&self.g_p, &all), 0.0, (&mut *more, &all))?;
        permute(gpu, -1.0, (&*temp, &all), 1.0, (&mut *more, &all))?;
        let u = (false, &self.u_p, ov);
        on.mul(
            (ov, ov, ov),
            1.0,
            (false, &*more, ov),
            u,
            1.0,
            (&mut self.y, ov),
        )?;
        gpu.stream().sync()
    }
}

/// The sigma at one precision.
pub struct Right<'l, T> {
    pub cut: Cut,
    pub fixed: Fixed<'l, T>,
    work: Work<'l, T>,
}

impl<'l, T: Real> Right<'l, T> {
    pub fn new(cut: Cut, fixed: Fixed<'l, T>, work: Work<'l, T>) -> Self {
        Right { cut, fixed, work }
    }

    /// `σ = A R` into `out` from `r`, both fp64 `[R2, R1]` on the device,
    /// σ2 exactly symmetric; `temp` is a column. The gemms' flops.
    pub fn apply(
        &mut self,
        gpu: &GpuResources,
        r: &impl DeviceSlice<f64>,
        out: &mut impl DeviceSliceMut<f64>,
        temp: &mut DeviceScratch<'_, f64>,
    ) -> Result<f64> {
        let flops = Cell::new(0.0);
        let on = Gemm { gpu, flops: &flops };
        self.take(gpu, r, temp)?;
        self.dress(on)?;
        self.fock(on)?;
        self.singles(on)?;
        self.ladder(on)?;
        self.doubles(on)?;
        self.sum(gpu, out, temp)?;
        Ok(flops.get())
    }

    /// R in its five layouts, permuted in fp64 and cast.
    fn take(
        &mut self,
        gpu: &GpuResources,
        r: &impl DeviceSlice<f64>,
        temp: &mut DeviceScratch<'_, f64>,
    ) -> Status {
        let (o, v, l2) = (self.cut.o, self.cut.v, self.cut.l2());
        let (orders, w) = (Orders::new(o, v), &mut self.work);
        let r2 = part(r, 0, l2);
        T::down(gpu, &part(r, l2, o * v), &mut w.r1)?;
        T::down(gpu, &r2, &mut w.r)?;
        let from = (&r2, &orders.as_is[0]);
        let s = stacked(o, v);
        let exchanged = s.permuted(&[0, 1, 3, 2]);
        let [pairs, crossed] = [&orders.pairs[0], &orders.crossed[0]];
        let plain = [(&mut w.r_p, pairs, None), (&mut w.r_x, crossed, None)];
        let u = [
            (&mut w.ur_p, pairs, Some(crossed)),
            (&mut w.ur_s, &s, Some(&exchanged)),
        ];
        for (to, at, less) in plain.into_iter().chain(u) {
            let scale = if less.is_some() { 2.0 } else { 1.0 };
            permute(gpu, scale, from, 0.0, (&mut *temp, at))?;
            if let Some(less) = less {
                permute(gpu, -1.0, from, 1.0, (&mut *temp, less))?;
            }
            T::down(gpu, &part(temp, 0, l2), to)?;
        }
        Ok(())
    }

    /// B̃ˣ's blocks, J̃ˣ and Zᴿ.
    fn dress(&mut self, on: Gemm<'_>) -> Status {
        let (q, o, v) = (self.cut.q, self.cut.o, self.cut.v);
        let (f, w, ov) = (&self.fixed, &mut self.work, o * v);
        let r1 = (false, &w.r1, v);
        on.vec(false, (q, ov), 1.0, &f.ov, &w.r1, 0.0, &mut w.j)?;
        // B̃ˣ_ki = Σ_b B_kb R_i^b.
        let long = q * o;
        let b = (false, &f.ov_t, long);
        on.mul((long, o, v), 1.0, b, r1, 0.0, (&mut w.oo_x, long))?;
        let b = (false, &f.ov, q);
        let to = (&mut w.oo_xt, q);
        on.batch((o, [q * v, 0, q * o]), (q, o, v), 1.0, b, r1, 0.0, to)?;
        // B̃ˣ_ai = Σ_b B̃_ab R_i^b − Σ_k R_k^a B̃_ki.
        let long = q * v;
        let b = (false, &f.vv_t, long);
        on.mul((long, o, v), 1.0, b, r1, 0.0, (&mut w.vo_x, long))?;
        let (b, r1_t) = ((false, &f.oo, q), (true, &w.r1, v));
        let to = (&mut w.vo_x, q);
        on.batch((o, [q * o, 0, q * v]), (q, v, o), -1.0, b, r1_t, 1.0, to)?;
        let b = (false, &f.vv, q);
        let to = (&mut w.vr, q);
        on.batch((v, [q * v, 0, q * o]), (q, o, v), 1.0, b, r1, 0.0, to)?;
        let (b, u) = ((false, &f.ov, q), (false, &w.ur_p, ov));
        on.mul((q, ov, ov), 1.0, b, u, 0.0, (&mut w.z, q))
    }

    /// `F̃ˣ_kc`, and `F′ˣ = F̃ˣ ∓ Φᴿ`'s two blocks.
    fn fock(&mut self, on: Gemm<'_>) -> Status {
        let (q, o, v) = (self.cut.q, self.cut.o, self.cut.v);
        let (f, w, ov, long) = (&self.fixed, &mut self.work, o * v, q * o);
        on.vec(true, (q, ov), 2.0, &f.ov, &w.j, 0.0, &mut w.fx_ov)?;
        let (b_t, xt) = ((true, &f.ov_t, long), (false, &w.oo_xt, long));
        on.mul((v, o, long), -1.0, b_t, xt, 1.0, (&mut w.fx_ov, v))?;

        on.vec(true, (q, o * o), 2.0, &f.oo, &w.j, 0.0, &mut w.fx_oo)?;
        let (xt, oo) = ((true, &w.oo_xt, long), (false, &f.oo, long));
        on.mul((o, o, long), -1.0, xt, oo, 1.0, (&mut w.fx_oo, o))?;
        let (f_ov, r1) = ((true, &f.f_ov, v), (false, &w.r1, v));
        on.mul((o, o, v), 1.0, f_ov, r1, 1.0, (&mut w.fx_oo, o))?;
        let wide = ov * v;
        let (g, u) = ((true, &f.g_p, wide), (false, &w.ur_p, wide));
        on.mul((o, o, wide), 1.0, g, u, 1.0, (&mut w.fx_oo, o))?;

        on.vec(true, (q, v * v), 2.0, &f.vv, &w.j, 0.0, &mut w.fx_vv)?;
        let vr = (false, &w.vr, long);
        on.mul((v, v, long), -1.0, b_t, vr, 1.0, (&mut w.fx_vv, v))?;
        let (f_ov, r1) = ((false, &f.f_ov, v), (true, &w.r1, v));
        on.mul((v, v, o), -1.0, f_ov, r1, 1.0, (&mut w.fx_vv, v))?;
        let wide = o * ov;
        let (g, u) = ((true, &f.g_s, wide), (false, &w.ur_s, wide));
        on.mul((v, v, wide), -1.0, g, u, 1.0, (&mut w.fx_vv, v))
    }

    /// σ1. F′ in place of F̃ holds A1ˣ's Z at t and B1ˣ's `(ki|lc)ˣ`.
    fn singles(&mut self, on: Gemm<'_>) -> Status {
        let (q, o, v) = (self.cut.q, self.cut.o, self.cut.v);
        let (f, w, ov) = (&self.fixed, &mut self.work, o * v);
        on.vec(true, (q, ov), 2.0, &f.vo, &w.j, 0.0, &mut w.s1)?;
        let long = q * o;
        let (vr, oo) = ((true, &w.vr, long), (false, &f.oo, long));
        on.mul((v, o, long), -1.0, vr, oo, 1.0, (&mut w.s1, v))?;
        let (f_vv, r1) = ((true, &f.f_vv, v), (false, &w.r1, v));
        on.mul((v, o, v), 1.0, f_vv, r1, 1.0, (&mut w.s1, v))?;
        let f_oo = (false, &f.f_oo, o);
        on.mul((v, o, o), -1.0, r1, f_oo, 1.0, (&mut w.s1, v))?;
        let long = q * v;
        let (vv, z) = ((true, &f.vv, long), (false, &w.z, long));
        on.mul((v, o, long), 1.0, vv, z, 1.0, (&mut w.s1, v))?;
        let long = o * ov;
        let (u, b) = ((true, &w.ur_s, long), (false, &f.ov_oo_t, long));
        on.mul((v, o, long), -1.0, u, b, 1.0, (&mut w.s1, v))?;
        on.vec(true, (ov, ov), 1.0, &w.ur_p, &f.f_ov, 1.0, &mut w.s1)?;
        on.vec(true, (ov, ov), 1.0, &f.u_p, &w.fx_ov, 1.0, &mut w.s1)
    }

    /// R2's ladder over `b ≤ a`, half of it at `b = a`: for each a, the
    /// tile `(ac|bd)~` at `[c, d, b]`, whose `c d` is R2's own order with i
    /// and j exchanged.
    fn ladder(&mut self, on: Gemm<'_>) -> Status {
        let (q, o, v) = (self.cut.q, self.cut.o, self.cut.v);
        let (f, w, oo, vv) = (&self.fixed, &mut self.work, o * o, v * v);
        on.gpu.stream().zero(&mut w.lad)?;
        for a in 0..v {
            let rows = part(&f.vv, a * q * v, q * v);
            let (ac, bd) = ((true, &rows, q), (false, &f.vv, q));
            let to = (&mut w.tile, v);
            on.mul((v, v * (a + 1), q), 1.0, ac, bd, 0.0, to)?;
            let r = (false, &w.r, vv);
            for (b, n, half) in [(0, a, 1.0), (a, 1, 0.5)] {
                if n == 0 {
                    continue;
                }
                let tile = part(&w.tile, b * vv, n * vv);
                let at = b + v * a;
                let len = w.lad.len() - at;
                let mut to = part_mut(&mut w.lad, at, len);
                let tile = (true, &tile, vv);
                on.mul((n, oo, vv), half, tile, r, 0.0, (&mut to, vv))?;
            }
        }
        Ok(())
    }

    /// Ŝˣ's terms and R1's ladder.
    fn doubles(&mut self, on: Gemm<'_>) -> Status {
        let (q, o, v) = (self.cut.q, self.cut.o, self.cut.v);
        let (f, w, ov, oo, vv) = (&self.fixed, &mut self.work, o * v, o * o, v * v);
        // B2: ½ R W + t (½ Σ_cd R_ij^cd (kc|ld) + Σ_c R_i^c (lj|kc)~).
        let (g, r) = ((true, &f.g, vv), (false, &w.r, vv));
        on.mul((oo, oo, vv), 0.5, g, r, 0.0, (&mut w.w, oo))?;
        let (b, r1) = ((false, &f.oo_ov, oo * o), (false, &w.r1, v));
        on.mul((oo * o, o, v), 1.0, b, r1, 1.0, (&mut w.w, oo * o))?;
        let (t, wx) = ((false, &f.t, vv), (false, &w.w, oo));
        on.mul((vv, oo, oo), 1.0, t, wx, 0.0, (&mut w.as_is, vv))?;
        let wt = (false, &f.w, oo);
        on.mul((vv, oo, oo), 0.5, r, wt, 1.0, (&mut w.as_is, vv))?;
        // E2.
        let long = v * oo;
        let (fp, r_b) = ((true, &f.f_vv, v), (false, &w.r, v));
        on.mul((v, long, v), 1.0, fp, r_b, 1.0, (&mut w.as_is, v))?;
        let (fp, t_b) = ((true, &w.fx_vv, v), (false, &f.t, v));
        on.mul((v, long, v), 1.0, fp, t_b, 1.0, (&mut w.as_is, v))?;
        let rows = (o, [vv * o, 0, vv * o]);
        let fp = (false, &f.f_oo, o);
        on.batch(rows, (vv, o, o), -1.0, r, fp, 1.0, (&mut w.as_is, vv))?;
        let fp = (false, &w.fx_oo, o);
        on.batch(rows, (vv, o, o), -1.0, t, fp, 1.0, (&mut w.as_is, vv))?;
        // The ladder's −Σ_k R_k^a Σ_cd t_ij^cd (kc|bd)~.
        let (m, r1_t) = ((false, &f.m, v), (true, &w.r1, v));
        let to = (&mut w.as_is, v);
        on.batch((oo, [ov, 0, vv]), (v, v, o), -1.0, m, r1_t, 1.0, to)?;

        // (ki|ac)ˣ = Σ_Q B̃ˣ_ki B̃_ac − Σ_l R_l^a (ki|lc)~.
        particle_hole(on, &self.cut, &f.vv, &w.oo_x, &mut w.e)?;
        let b = (false, &f.ov_oo, ov);
        let to = (&mut w.e, ov);
        on.batch((o, [ov * o, 0, ov * v]), (ov, v, o), -1.0, b, r1_t, 1.0, to)?;
        // D2, A2's (ai|bj)ˣ and C2's half by pairs.
        let size = (ov, ov, ov);
        let (u, y) = ((false, &w.ur_p, ov), (false, &f.y, ov));
        on.mul(size, 0.5, u, y, 0.0, (&mut w.pairs, ov))?;
        let (t, e) = ((false, &f.t_p, ov), (false, &w.e, ov));
        on.mul(size, -1.0, t, e, 1.0, (&mut w.pairs, ov))?;
        let (b, bx) = ((true, &f.vo_z, q), (false, &w.vo_x, q));
        on.mul((ov, ov, q), 1.0, b, bx, 1.0, (&mut w.pairs, ov))?;
        // C2.
        let t = (false, &f.t_x, ov);
        on.mul(size, -1.0, t, e, 0.0, (&mut w.crossed, ov))?;
        let (r, x) = ((false, &w.r_x, ov), (false, &f.x, ov));
        on.mul(size, -1.0, r, x, 0.0, (&mut w.both, ov))
    }

    /// σ in fp64, `σ2 = X + P X`.
    fn sum(
        &mut self,
        gpu: &GpuResources,
        out: &mut impl DeviceSliceMut<f64>,
        temp: &mut DeviceScratch<'_, f64>,
    ) -> Status {
        let (o, v, l2) = (self.cut.o, self.cut.v, self.cut.l2());
        let (orders, w) = (Orders::new(o, v), &self.work);
        let to = orders.as_is[0];
        let mut first = 0.0;
        for (x, places) in [
            (&w.lad, &[(1.0, &orders.swapped[0])][..]),
            (&w.as_is, &[(1.0, &orders.as_is[0])]),
            (&w.pairs, &[(1.0, &orders.pairs[0])]),
            (&w.crossed, &[(1.0, &orders.crossed[0])]),
            (
                &w.both,
                &[(0.5, &orders.pairs[0]), (1.0, &orders.crossed[0])],
            ),
        ] {
            T::up(gpu, x, &mut part_mut(temp, 0, l2))?;
            for &(scale, at) in places {
                permute(gpu, scale, (&*temp, at), first, (&mut *out, &to))?;
                first = 1.0;
            }
        }
        {
            let x = part_of(out, l2);
            gpu.stream().copy_device(&mut part_mut(temp, 0, l2), &x)?;
        }
        permute(gpu, 1.0, (&*temp, &orders.as_is[1]), 1.0, (&mut *out, &to))?;
        T::up(gpu, &w.s1, &mut part_mut(out, l2, o * v))
    }
}

/// The head of a mutable slice, read.
fn part_of<'a>(of: &'a impl DeviceSliceMut<f64>, len: usize) -> fb_core_gpu::device::Part<'a, f64> {
    part(of, 0, len)
}
