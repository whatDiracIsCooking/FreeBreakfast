//! `ccsd_columns`' right sigma over m columns (`../ccsd_columns/sigma.rs`,
//! whose header has the equations and the layouts), generic in its
//! precision.
//!
//! Three things differ, and no fp64 result does:
//!
//! - what the amplitudes alone give is formed in fp64 and cast
//!   ([`Sigma::cast_from`]);
//! - `fb_recipes`' `permute` takes f64 alone, so an fp32 one is a cast up,
//!   the permute, and a cast down, through two fp64 arrays the fp64 sigma
//!   lends ([`Sigma::lend`]), since the two never run together;
//! - the ladder's slices are kept and go into Ŝ together at its end, so that
//!   Ŝ is cast once and not once a tile.

use std::cell::{Cell, RefCell};
use std::sync::Mutex;

use fb_cc::ccsd::dress::{DressPhase, Dressed, Ends, Undressed};
use fb_cc::ccsd::iteration::{Cut, home};
use fb_cc::ccsd::{OrbitalCounts, Share};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Plain, Span};
use fb_core_gpu::device::{
    Blas, DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, PartMut, part,
    part_mut,
};
use fb_recipes::cast;
use fb_recipes::einsum::{Block, permute};

/// Two fp64 arrays an fp32 permute works in; none for an fp64 sigma.
pub struct Temps<'t>(RefCell<Option<[PartMut<'t, f64>; 2]>>);

impl Temps<'_> {
    pub fn none() -> Self {
        Temps(RefCell::new(None))
    }
}

/// The GPU and the permutes' arrays.
#[derive(Clone, Copy)]
pub struct Gpu<'a, 't> {
    pub on: &'a GpuResources,
    pub temps: &'a Temps<'t>,
}

/// One block of a permute: its place in the input, its shape there and in
/// the output.
type Move = (usize, Block, Block);

/// A sigma's precision.
pub trait Real: Blas + Plain {
    fn of(x: f64) -> Self;

    /// `out = α in + β out` over each block of `moves`; the casts taken.
    fn permute(
        gpu: Gpu<'_, '_>,
        alpha: f64,
        input: &impl DeviceSlice<Self>,
        beta: f64,
        out: &mut impl DeviceSliceMut<Self>,
        moves: &[Move],
    ) -> Result<u64>;
}

impl Real for f64 {
    fn of(x: f64) -> f64 {
        x
    }

    fn permute(
        gpu: Gpu<'_, '_>,
        alpha: f64,
        input: &impl DeviceSlice<f64>,
        beta: f64,
        out: &mut impl DeviceSliceMut<f64>,
        moves: &[Move],
    ) -> Result<u64> {
        for (at, from, to) in moves {
            let input = part(input, *at, input.len() - at);
            permute(gpu.on, alpha, (&input, from), beta, (&mut *out, to))?;
        }
        Ok(0)
    }
}

impl Real for f32 {
    fn of(x: f64) -> f32 {
        x as f32
    }

    fn permute(
        gpu: Gpu<'_, '_>,
        alpha: f64,
        input: &impl DeviceSlice<f32>,
        beta: f64,
        out: &mut impl DeviceSliceMut<f32>,
        moves: &[Move],
    ) -> Result<u64> {
        let mut temps = gpu.temps.0.borrow_mut();
        let [a, b] = (temps.as_mut()).ok_or_else(|| Error::config("an fp32 permute's arrays"))?;
        let reach = |x: usize, at: usize, of: &Block| x.max(at + of.reach());
        let n_in = moves.iter().fold(0, |x, (at, from, _)| reach(x, *at, from));
        let n_out = moves.iter().fold(0, |x, (_, _, to)| reach(x, 0, to));
        cast(gpu.on, &part(input, 0, n_in), &mut part_mut(a, 0, n_in))?;
        let whole = beta != 0.0;
        if whole {
            cast(gpu.on, &part(out, 0, n_out), &mut part_mut(b, 0, n_out))?;
        }
        f64::permute(gpu, alpha, &*a, beta, b, moves)?;
        cast(gpu.on, &part(b, 0, n_out), &mut part_mut(out, 0, n_out))?;
        Ok(2 + u64::from(whole))
    }
}

/// What a sigma asks of the card.
#[derive(Default)]
pub struct Meter {
    pub flops: Cell<f64>,
    pub gemms: Cell<u64>,
    pub permutes: Cell<u64>,
    pub casts: Cell<u64>,
    /// Skips every gemm, so that what is left is timed alone.
    pub dry: Cell<bool>,
}

impl Meter {
    pub fn reset(&self) {
        self.flops.set(0.0);
        self.gemms.set(0);
        self.permutes.set(0);
        self.casts.set(0);
    }
}

fn int(x: usize) -> Result<i32> {
    i32::try_from(x).map_err(|_| Error::config("an extent past an i32"))
}

/// The GPU and its meter.
#[derive(Clone, Copy)]
struct On<'a, 't> {
    gpu: Gpu<'a, 't>,
    meter: &'a Meter,
}

impl On<'_, '_> {
    /// `C[M, N] = α A[M, K] B[K, N] + β C`, row-major; `a.1` says A is
    /// stored `[K, M]`, `b.1` that B is stored `[N, K]`.
    fn mm<T: Real>(
        &self,
        alpha: f64,
        a: (&impl DeviceSlice<T>, bool),
        b: (&impl DeviceSlice<T>, bool),
        beta: f64,
        c: &mut impl DeviceSliceMut<T>,
        [m, n, k]: [usize; 3],
    ) -> Status {
        self.meter
            .flops
            .set(self.meter.flops.get() + 2.0 * (m * n * k) as f64);
        self.meter.gemms.set(self.meter.gemms.get() + 1);
        if self.meter.dry.get() {
            return Ok(());
        }
        let (m, n, k) = (int(m)?, int(n)?, int(k)?);
        let (gpu, alpha, beta) = (self.gpu.on, T::of(alpha), T::of(beta));
        let (op_a, lda) = if a.1 { (OP_T, m) } else { (OP_N, k) };
        let (op_b, ldb) = if b.1 { (OP_T, k) } else { (OP_N, n) };
        if n == 1 && !a.1 {
            return gpu.gemv(OP_T, k, m, alpha, a.0, k, b.0, beta, c);
        }
        gpu.gemm(op_b, op_a, n, m, k, alpha, b.0, ldb, a.0, lda, beta, c, n)
    }

    /// `out = α in + β out`, `out` dense of extents `dims` and its axis k
    /// the input's axis `axes[k]`, the input dense too.
    fn perm<T: Real>(
        &self,
        alpha: f64,
        input: &impl DeviceSlice<T>,
        axes: &[usize],
        beta: f64,
        out: &mut impl DeviceSliceMut<T>,
        dims: &[usize],
    ) -> Status {
        let mut from = vec![0; dims.len()];
        for (k, &axis) in axes.iter().enumerate() {
            from[axis] = dims[k];
        }
        let from = Block::whole(&from).permuted(axes);
        self.moves(alpha, input, beta, out, &[(0, from, Block::whole(dims))])
    }

    /// `out = α in + β out` over each block of `moves`.
    fn moves<T: Real>(
        &self,
        alpha: f64,
        input: &impl DeviceSlice<T>,
        beta: f64,
        out: &mut impl DeviceSliceMut<T>,
        moves: &[Move],
    ) -> Status {
        let meter = self.meter;
        meter
            .permutes
            .set(meter.permutes.get() + moves.len() as u64);
        let casts = T::permute(self.gpu, alpha, input, beta, out, moves)?;
        meter.casts.set(meter.casts.get() + casts);
        Ok(())
    }
}

macro_rules! tenants {
    ($($(#[$doc:meta])* $name:ident,)*) => {
        struct Spans<T> { $($name: Span<T>,)* }
        /// The sigma's device buffers.
        struct Held<'l, T> { $($(#[$doc])* $name: DeviceScratch<'l, T>,)* }
        impl<T: Plain> Spans<T> {
            fn carve<'l>(self, scratch: &'l Lease<'_>) -> Held<'l, T> {
                Held { $($name: scratch.device(0, self.$name),)* }
            }
        }
    };
}

tenants! {
    /// `B̃_oo`, `B̃_vo`, `B_ov` and `B̃_vv`.
    b_oo, b_vo, b_ov, b_vv,
    /// `B̃_oo` as `[k, i, Q]` and `B_ov` as `[c, k, Q]`.
    b_oo_t, b_ov_t,
    t1,
    /// t2 and `(ia|jb)`, native.
    t2, g,
    /// `u` paired direct, and t2 paired exchanged.
    ut, et,
    /// `X_kiac` and `Y_aikc` at `[ia, kc]`, each with its quadratic part
    /// doubled.
    x, y,
    /// `B̃_Q,bj + Z_Q,jb` at `[j, b, Q]`, and Z at `[a, k, Q]`.
    vz, zt,
    /// `W_klij` at `[i, j, k, l]`, and `H[l, i, j, b]`.
    w, h,
    /// `F̃_kc`, `F̃_ab`, `F̃_ki + Σ_Qd B_Q,kd Z_Q,id`, `F′_bc`, and `F′_ki` at
    /// `[i, k]`.
    f_ov, f_vv, f_oo, fp_vv, fp_oo,
    /// A turn's own, m columns each: u(R), R2 exchanged, `(ki|ac)ˣ`'s first
    /// half and a result, each m o² v²; the ladder's tile and its copy are
    /// in the first two.
    up, ep, kp, c,
    /// R1 as `[x, a, i]`, `B̃ˣ_ki` at `[x, i, k, Q]` and permuted, `J̃ˣ`.
    rt, ox, ow, jx,
    /// `Σ_c B̃_Q,ac R_i^c`, then `B̃ˣ_ai`, at `[x, i, a, Q]`; permuted; a
    /// summand; `Zᴿ`.
    p, pp, pq, zr,
    /// `F̃ˣ`'s blocks, with Φᴿ, and the small ones.
    fx_ov, fx_oo, fx_vv, tmp, phi_vv,
}

/// The layout of a sigma over at most `m` columns.
pub struct Plan<T> {
    spans: Spans<T>,
    m: usize,
    /// Its device bytes: those of the amplitudes alone, then a turn's.
    pub bytes: [usize; 2],
}

/// The layout at `cut` and `m`, into `device`.
pub fn plan<T>(cut: &Cut, m: usize, device: &mut Layout) -> Result<Plan<T>> {
    let (q, o, v, l2) = (cut.q, cut.o, cut.v, cut.l2());
    if o > v || v > o * o {
        return Err(Error::config(
            "the prototype's scratch is cut for o ≤ v ≤ o²",
        ));
    }
    let start = device.bytes();
    let (oo, ov, vv) = (o * o, o * v, v * v);
    // The start's own temporaries are the turn's, v³ the widest.
    let wide = m * l2;
    let b_oo = device.span(q * oo);
    let [b_vo, b_ov] = [(); 2].map(|()| device.span(q * ov));
    let b_vv = device.span(q * vv);
    let b_oo_t = device.span(q * oo);
    let b_ov_t = device.span(q * ov);
    let t1 = device.span(ov);
    let [t2, g, ut, et, x, y] = [(); 6].map(|()| device.span(l2));
    let [vz, zt] = [(); 2].map(|()| device.span(q * ov));
    let w = device.span(oo * oo);
    let h = device.span(oo * ov);
    let f_ov = device.span(ov);
    let f_vv = device.span(vv);
    let f_oo = device.span(oo);
    let fp_vv = device.span(vv);
    let fp_oo = device.span(oo);
    let fixed = device.bytes() - start;
    // Lent to an fp32 sigma, whose permutes reach q o v too.
    let [up, ep] = [(); 2].map(|()| device.span(wide.max(m * q * ov)));
    let [kp, c] = [(); 2].map(|()| device.span(wide));
    let rt = device.span(m * ov);
    let [ox, ow] = [(); 2].map(|()| device.span(m * q * oo));
    let jx = device.span(m * q);
    let [p, pp, pq, zr] = [(); 4].map(|()| device.span(m * q * ov));
    let fx_ov = device.span(m * ov);
    let fx_oo = device.span(m * oo);
    let fx_vv = device.span(m * vv);
    let tmp = device.span(m * ov);
    let phi_vv = device.span(m * vv);
    let spans = Spans {
        b_oo,
        b_vo,
        b_ov,
        b_vv,
        b_oo_t,
        b_ov_t,
        t1,
        t2,
        g,
        ut,
        et,
        x,
        y,
        vz,
        zt,
        w,
        h,
        f_ov,
        f_vv,
        f_oo,
        fp_vv,
        fp_oo,
        up,
        ep,
        kp,
        c,
        rt,
        ox,
        ow,
        jx,
        p,
        pp,
        pq,
        zr,
        fx_ov,
        fx_oo,
        fx_vv,
        tmp,
        phi_vv,
    };
    Ok(Plan {
        spans,
        m,
        bytes: [fixed, device.bytes() - start - fixed],
    })
}

/// What [`Sigma::start`] works through: the crate's dress phase, in a
/// sigma's `c` of `m` columns, and its pinned ends.
pub struct StartPlan {
    dress: DressPhase,
    staging: Span<f64>,
    h_dress: Span<f64>,
}

pub fn start_plan(cut: &Cut, m: usize, pinned: &mut Layout) -> Result<StartPlan> {
    let orbitals = OrbitalCounts {
        n_frz: cut.f,
        n_act: cut.o,
        n_vir: cut.v,
    };
    let dress = DressPhase::new(cut.q, orbitals, size_of::<f64>() * m * cut.l2())?;
    Ok(StartPlan {
        staging: pinned.span(cut.l2().max(cut.q * cut.o * cut.v)),
        h_dress: pinned.span(dress.staging_len()),
        dress,
    })
}

/// What the start reads on the host.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub eps: &'a [f64],
    pub store: [&'a [f64]; 3],
    pub t1: &'a [f64],
    pub t2: &'a [f64],
}

pub struct Sigma<'l, T> {
    cut: Cut,
    m: usize,
    on: Held<'l, T>,
    pub meter: Meter,
}

/// The start's own half of an fp64 sigma.
struct Start<'l> {
    staging: Option<PinnedScratch<'l, f64>>,
    h_dress: Option<PinnedScratch<'l, f64>>,
    dress: DressPhase,
}

/// A doubles tensor's axes from `[x, i, j, a, b]` to the paired direct
/// `[x, i, a, j, b]` and back, each its own inverse; and to the paired
/// exchanged `E(ia,jb) = R_ij^ba`, and from `C(ib,ja)` to `[x, i, j, a, b]`.
const DIRECT: [usize; 5] = [0, 1, 3, 2, 4];
const EXCHANGED: [usize; 5] = [0, 1, 4, 2, 3];
const SWAPPED: [usize; 5] = [0, 1, 3, 4, 2];

impl<'l, T: Real> Sigma<'l, T> {
    pub fn new(cut: &Cut, plan: Plan<T>, scratch: &'l Lease<'_>) -> Sigma<'l, T> {
        Sigma {
            cut: *cut,
            m: plan.m,
            on: plan.spans.carve(scratch),
            meter: Meter::default(),
        }
    }
}

impl<'l> Sigma<'l, f64> {
    /// Every block the amplitudes alone give.
    pub fn start(
        &mut self,
        gpu: &GpuResources,
        ring: &ForkStream,
        plan: StartPlan,
        scratch: &'l Lease<'_>,
        from: &Source<'_>,
    ) -> Status {
        let mut by = Start {
            staging: Some(scratch.pinned(0, plan.staging)),
            h_dress: Some(scratch.pinned(0, plan.h_dress)),
            dress: plan.dress,
        };
        let gpu = Gpu {
            on: gpu,
            temps: &Temps::none(),
        };
        let fock = self.dressed(gpu, ring, &mut by, from)?;
        self.integrals(gpu, &mut by, from, &fock)?;
        self.intermediates(gpu)?;
        self.singles_through_t2(gpu)
    }

    /// Two arrays of its turn, for an fp32 sigma's permutes.
    pub fn lend(&mut self) -> Temps<'_> {
        let [a, b] = [&mut self.on.up, &mut self.on.ep].map(|x| {
            let len = x.len();
            part_mut(x, 0, len)
        });
        Temps(RefCell::new(Some([a, b])))
    }

    /// The dressed slabs on the device, by the crate's dress phase, and F̃.
    fn dressed(
        &mut self,
        gpu: Gpu<'_, '_>,
        ring: &ForkStream,
        by: &mut Start<'_>,
        from: &Source<'_>,
    ) -> Result<Vec<f64>> {
        let [oo, vo, ov, _, shares] = by.dress.host_lens();
        let [mut oo, mut vo, mut ov, mut shares] = [oo, vo, ov, shares].map(|n| vec![0.0; n]);
        {
            let host = Mutex::new(Dressed {
                oo: &mut oo,
                vo: &mut vo,
                ov: &mut ov,
                vv: &mut [],
                shares: &mut shares,
            });
            let len = self.on.b_vv.len();
            let back = by.dress.run_share(
                Share {
                    k: 0,
                    n_gpus: 1,
                    gpu: gpu.on,
                    ring,
                },
                home(&mut by.h_dress)?,
                Undressed {
                    store: from.store,
                    t1: from.t1,
                },
                &mut part_mut(&mut self.on.c, 0, by.dress.device_len()),
                Ends {
                    host: &host,
                    vv: Some(part_mut(&mut self.on.b_vv, 0, len)),
                },
            )?;
            by.h_dress = Some(back);
        }
        let n = self.cut.f + self.cut.o + self.cut.v;
        let mut fock = vec![0.0; n * n];
        by.dress.fock(from.eps, from.t1, &shares, &mut fock);
        for (to, data) in [
            (&mut self.on.b_oo, &oo),
            (&mut self.on.b_vo, &vo),
            (&mut self.on.b_ov, &ov),
        ] {
            up(gpu.on, &mut by.staging, to, data)?;
        }
        Ok(fock)
    }

    /// t, `(ia|jb)`, F̃'s blocks and the B slabs' transposes up.
    fn integrals(
        &mut self,
        gpu: Gpu<'_, '_>,
        by: &mut Start<'_>,
        from: &Source<'_>,
        fock: &[f64],
    ) -> Status {
        let (f, o, v, q) = (self.cut.f, self.cut.o, self.cut.v, self.cut.q);
        let n = f + o + v;
        let block = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| -> Vec<f64> {
            rows.flat_map(|p| fock[p * n + cols.start..p * n + cols.end].to_vec())
                .collect()
        };
        let (occ, vir) = (f..f + o, f + o..n);
        let m = &mut self.on;
        up(gpu.on, &mut by.staging, &mut m.t2, from.t2)?;
        up(gpu.on, &mut by.staging, &mut m.t1, from.t1)?;
        up(
            gpu.on,
            &mut by.staging,
            &mut m.f_ov,
            &block(occ.clone(), vir.clone()),
        )?;
        up(
            gpu.on,
            &mut by.staging,
            &mut m.f_vv,
            &block(vir.clone(), vir),
        )?;
        up(
            gpu.on,
            &mut by.staging,
            &mut m.f_oo,
            &block(occ.clone(), occ),
        )?;
        let on = On {
            gpu,
            meter: &self.meter,
        };
        on.perm(1.0, &m.b_oo, &[1, 0, 2], 0.0, &mut m.b_oo_t, &[o, o, q])?;
        on.perm(1.0, &m.b_ov, &[1, 0, 2], 0.0, &mut m.b_ov_t, &[v, o, q])?;
        let ov = o * v;
        on.mm(
            1.0,
            (&m.b_ov, false),
            (&m.b_ov, true),
            0.0,
            &mut m.c,
            [ov, ov, q],
        )?;
        on.perm(1.0, &m.c, &[0, 2, 1, 3], 0.0, &mut m.g, &[o, o, v, v])
    }

    /// u, X, Y, Z, W and F′ at t.
    fn intermediates(&mut self, gpu: Gpu<'_, '_>) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let (ov, oo, vv) = (o * v, o * o, v * v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        let paired = [o, v, o, v];
        let (direct, exchanged) = ([0, 2, 1, 3], [0, 3, 1, 2]);
        on.perm(2.0, &m.t2, &direct, 0.0, &mut m.ut, &paired)?;
        on.perm(1.0, &m.t2, &exchanged, 0.0, &mut m.et, &paired)?;
        on.perm(-1.0, &m.et, &[0, 1, 2, 3], 1.0, &mut m.ut, &paired)?;
        // (ki|ac)~ at [i, k, a, c], into X and −Y.
        on.mm(
            1.0,
            (&m.b_oo, false),
            (&m.b_vv, true),
            0.0,
            &mut m.c,
            [oo, vv, q],
        )?;
        on.perm(1.0, &m.c, &direct, 0.0, &mut m.x, &paired)?;
        on.perm(-1.0, &m.c, &direct, 0.0, &mut m.y, &paired)?;
        // X −= Σ_ld t_li^ad (kd|lc); Y += 2 (ai|kc)~ + Σ_ld u_il^ad L_ldkc.
        let square = [ov, ov, ov];
        on.perm(1.0, &m.g, &exchanged, 0.0, &mut m.ep, &paired)?;
        on.mm(-1.0, (&m.et, false), (&m.ep, false), 1.0, &mut m.x, square)?;
        on.perm(2.0, &m.g, &direct, 0.0, &mut m.up, &paired)?;
        on.perm(-1.0, &m.ep, &[0, 1, 2, 3], 1.0, &mut m.up, &paired)?;
        on.mm(1.0, (&m.ut, false), (&m.up, false), 1.0, &mut m.y, square)?;
        on.mm(
            2.0,
            (&m.b_vo, false),
            (&m.b_ov, true),
            1.0,
            &mut m.y,
            [ov, ov, q],
        )?;
        // Z at [i, d, Q], then its two forms, and Σ_Qd B_kd Z_id into F̃_ki.
        on.mm(
            1.0,
            (&m.ut, false),
            (&m.b_ov, false),
            0.0,
            &mut m.vz,
            [ov, q, ov],
        )?;
        on.perm(1.0, &m.vz, &[1, 0, 2], 0.0, &mut m.zt, &[v, o, q])?;
        on.perm(1.0, &m.f_oo, &[1, 0], 0.0, &mut m.fp_oo, &[o, o])?;
        on.mm(
            1.0,
            (&m.b_ov, false),
            (&m.vz, true),
            1.0,
            &mut m.f_oo,
            [o, o, v * q],
        )?;
        on.perm(1.0, &m.b_vo, &[0, 1, 2], 1.0, &mut m.vz, &[o, v, q])?;
        // W = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld).
        on.mm(
            1.0,
            (&m.b_oo, false),
            (&m.b_oo, true),
            0.0,
            &mut m.c,
            [oo, oo, q],
        )?;
        on.perm(1.0, &m.c, &direct, 0.0, &mut m.w, &[o, o, o, o])?;
        on.mm(
            1.0,
            (&m.t2, false),
            (&m.g, true),
            1.0,
            &mut m.w,
            [oo, oo, vv],
        )?;
        // F′ = F̃ ∓ Φ.
        on.perm(1.0, &m.ut, &direct, 0.0, &mut m.c, &[o, o, v, v])?;
        on.perm(1.0, &m.f_vv, &[0, 1], 0.0, &mut m.fp_vv, &[v, v])?;
        on.mm(
            -1.0,
            (&m.c, true),
            (&m.g, false),
            1.0,
            &mut m.fp_vv,
            [v, v, oo * v],
        )?;
        on.mm(
            1.0,
            (&m.c, false),
            (&m.g, true),
            1.0,
            &mut m.fp_oo,
            [o, o, o * vv],
        )
    }

    /// `H[l, i, j, b] = Σ_kc [(ki|lc)~ t_kj^cb + (kj|lc)~ t_ki^bc] − Σ_cd
    /// t_ij^cd (lc|bd)~`: what `Σ_l R_l^a H_lijb` adds to Ŝ is C2ˣ's, D2ˣ's
    /// and the mixed ladder's part in `B̃ˣ_ac = −Σ_l R_l^a B_lc`.
    fn singles_through_t2(&mut self, gpu: Gpu<'_, '_>) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let (ov, oo, vv) = (o * v, o * o, v * v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        on.mm(
            1.0,
            (&m.b_ov, false),
            (&m.b_oo, true),
            0.0,
            &mut m.c,
            [ov, oo, q],
        )?;
        // [l, c, i, k] to [l, i, k, c].
        on.perm(1.0, &m.c, &[0, 2, 3, 1], 0.0, &mut m.kp, &[o, o, o, v])?;
        on.perm(1.0, &m.t2, &[0, 2, 1, 3], 0.0, &mut m.c, &[o, v, o, v])?;
        on.mm(
            1.0,
            (&m.kp, false),
            (&m.c, false),
            0.0,
            &mut m.h,
            [oo, ov, ov],
        )?;
        on.mm(
            1.0,
            (&m.kp, false),
            (&m.et, false),
            0.0,
            &mut m.c,
            [oo, ov, ov],
        )?;
        on.perm(1.0, &m.c, &[0, 2, 1, 3], 1.0, &mut m.h, &[o, o, o, v])?;
        for l in 0..o {
            let b = part(&m.b_ov, l * v * q, v * q);
            on.mm(1.0, (&b, false), (&m.b_vv, true), 0.0, &mut m.c, [v, vv, q])?;
            on.perm(1.0, &m.c, &[1, 0, 2], 0.0, &mut m.kp, &[v, v, v])?;
            let mut h = part_mut(&mut m.h, l * oo * v, oo * v);
            on.mm(
                -1.0,
                (&m.t2, false),
                (&m.kp, true),
                1.0,
                &mut h,
                [oo, v, vv],
            )?;
        }
        Ok(())
    }
}

impl<T: Real> Sigma<'_, T> {
    /// `σ = A R` over `n ≤ m` columns: `r2` and `s2` `[x, i, j, a, b]`, `r1`
    /// and `s1` `[x, i, a]`, each R2 with the pair symmetry, each σ2 exactly
    /// symmetric. Enqueue-only, with no host wait and no copy.
    /// An fp32 sigma's `gpu` holds what [`Sigma::lend`] gave.
    pub fn apply(
        &mut self,
        gpu: Gpu<'_, '_>,
        n: usize,
        [r2, r1]: [&impl DeviceSlice<T>; 2],
        [s2, s1]: [&mut impl DeviceSliceMut<T>; 2],
    ) -> Status {
        assert!(n <= self.m, "{n} columns in a sigma cut for {}", self.m);
        self.doubles_laid(gpu, n, r2)?;
        self.dress_along(gpu, n, r1)?;
        self.singles(gpu, n, r1, s1)?;
        self.pairs(gpu, n, s2)?;
        self.occupied(gpu, n, r2, s2)?;
        self.ladder(gpu, n, r2, s2)?;
        // σ2 = Ŝ + P Ŝ.
        let (o, v) = (self.cut.o, self.cut.v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let native = [n, o, o, v, v];
        on.perm(1.0, s2, &[0, 2, 1, 4, 3], 0.0, &mut self.on.c, &native)?;
        on.perm(1.0, &self.on.c, &[0, 1, 2, 3, 4], 1.0, s2, &native)
    }

    /// u(R) and R2 exchanged, paired, and Φᴿ into `F′ˣ`'s places.
    fn doubles_laid(&mut self, gpu: Gpu<'_, '_>, n: usize, r2: &impl DeviceSlice<T>) -> Status {
        let (o, v) = (self.cut.o, self.cut.v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        let (native, paired) = ([n, o, o, v, v], [n, o, v, o, v]);
        on.perm(2.0, r2, &[0, 1, 2, 3, 4], 0.0, &mut m.c, &native)?;
        on.perm(-1.0, r2, &[0, 1, 2, 4, 3], 1.0, &mut m.c, &native)?;
        on.perm(1.0, r2, &EXCHANGED, 0.0, &mut m.ep, &paired)?;
        on.perm(1.0, &m.c, &DIRECT, 0.0, &mut m.up, &paired)?;
        // Φᴿ_bc = Σ_lkd u(R)_lk^db (ld|kc), Φᴿ_kj at [x, j, k].
        let l2 = self.cut.l2();
        for x in 0..n {
            let u = part(&m.c, x * l2, l2);
            let mut to = part_mut(&mut m.phi_vv, x * v * v, v * v);
            on.mm(
                1.0,
                (&u, true),
                (&m.g, false),
                0.0,
                &mut to,
                [v, v, o * o * v],
            )?;
        }
        on.mm(
            1.0,
            (&m.c, false),
            (&m.g, true),
            0.0,
            &mut m.fx_oo,
            [n * o, o, o * v * v],
        )
    }

    /// `B̃ˣ_ki`, `Σ_c B̃_ac R_i^c`, `J̃ˣ` and `F̃ˣ`'s ov, oo and vv, with Φᴿ.
    fn dress_along(&mut self, gpu: Gpu<'_, '_>, n: usize, r1: &impl DeviceSlice<T>) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let (ov, oo, vv, no, nv) = (o * v, o * o, v * v, n * o, n * v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        on.perm(1.0, r1, &[0, 2, 1], 0.0, &mut m.rt, &[n, v, o])?;
        on.mm(
            1.0,
            (r1, false),
            (&m.b_ov_t, false),
            0.0,
            &mut m.ox,
            [no, o * q, v],
        )?;
        on.mm(
            1.0,
            (r1, false),
            (&m.b_ov, false),
            0.0,
            &mut m.jx,
            [n, q, ov],
        )?;
        // Σ_c B̃_ac R_i^c over B̃_ca, whose leading axis the gemm contracts:
        // B̃_ac = B̃_ca + Σ_k (t_k^c B_ka − t_k^a B_kc).
        on.mm(
            1.0,
            (r1, false),
            (&m.b_vv, false),
            0.0,
            &mut m.p,
            [no, v * q, v],
        )?;
        on.mm(1.0, (r1, false), (&m.t1, true), 0.0, &mut m.tmp, [no, o, v])?;
        on.mm(
            1.0,
            (&m.tmp, false),
            (&m.b_ov, false),
            1.0,
            &mut m.p,
            [no, v * q, o],
        )?;
        on.perm(1.0, &m.ox, &[2, 0, 1, 3], 0.0, &mut m.ow, &[o, n, o, q])?;
        on.mm(
            -1.0,
            (&m.t1, true),
            (&m.ow, false),
            0.0,
            &mut m.pq,
            [v, no * q, o],
        )?;
        on.perm(1.0, &m.pq, &[1, 2, 0, 3], 1.0, &mut m.p, &[n, o, v, q])?;
        on.perm(1.0, &m.ox, &[0, 2, 1, 3], 0.0, &mut m.ow, &[n, o, o, q])?;
        on.perm(1.0, &m.p, &[0, 2, 1, 3], 0.0, &mut m.pp, &[n, v, o, q])?;
        // F̃ˣ_kc.
        on.mm(
            -1.0,
            (&m.ow, false),
            (&m.b_ov_t, true),
            0.0,
            &mut m.fx_ov,
            [no, v, o * q],
        )?;
        on.mm(
            2.0,
            (&m.jx, false),
            (&m.b_ov, true),
            1.0,
            &mut m.fx_ov,
            [n, ov, q],
        )?;
        // F′ˣ_kj at [x, j, k], on Φᴿ.
        on.mm(
            -1.0,
            (&m.ow, false),
            (&m.b_oo, true),
            0.0,
            &mut m.tmp,
            [no, o, o * q],
        )?;
        on.perm(1.0, &m.tmp, &[0, 2, 1], 1.0, &mut m.fx_oo, &[n, o, o])?;
        on.mm(
            1.0,
            (r1, false),
            (&m.f_ov, true),
            1.0,
            &mut m.fx_oo,
            [no, o, v],
        )?;
        on.mm(
            2.0,
            (&m.jx, false),
            (&m.b_oo, true),
            1.0,
            &mut m.fx_oo,
            [n, oo, q],
        )?;
        // F′ˣ_bc.
        on.mm(
            -1.0,
            (&m.pp, false),
            (&m.b_ov_t, true),
            0.0,
            &mut m.fx_vv,
            [nv, v, o * q],
        )?;
        on.mm(
            -1.0,
            (&m.rt, false),
            (&m.f_ov, false),
            1.0,
            &mut m.fx_vv,
            [nv, v, o],
        )?;
        on.mm(
            2.0,
            (&m.jx, false),
            (&m.b_vv, true),
            1.0,
            &mut m.fx_vv,
            [n, vv, q],
        )?;
        on.perm(-1.0, &m.phi_vv, &[0, 1, 2], 1.0, &mut m.fx_vv, &[n, v, v])
    }

    /// σ1, and `B̃ˣ_ai` into `p`.
    fn singles(
        &mut self,
        gpu: Gpu<'_, '_>,
        n: usize,
        r1: &impl DeviceSlice<T>,
        s1: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let (ov, no, nv) = (o * v, n * o, n * v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        // At [x, a, i]: D1ˣ's exchange and −x F̃, A1ˣ's B̃ˣ_ad Z, then B1ˣ's.
        on.mm(
            -1.0,
            (&m.pp, false),
            (&m.b_oo, true),
            0.0,
            &mut m.tmp,
            [nv, o, o * q],
        )?;
        on.mm(
            -1.0,
            (&m.rt, false),
            (&m.f_oo, false),
            1.0,
            &mut m.tmp,
            [nv, o, o],
        )?;
        on.mm(
            1.0,
            (&m.up, false),
            (&m.b_ov, false),
            0.0,
            &mut m.zr,
            [n * ov, q, ov],
        )?;
        on.perm(1.0, &m.zr, &[0, 2, 1, 3], 0.0, &mut m.pp, &[n, v, o, q])?;
        on.mm(
            -1.0,
            (&m.pp, false),
            (&m.b_oo, true),
            1.0,
            &mut m.tmp,
            [nv, o, o * q],
        )?;
        // At [x, i, a].
        on.mm(1.0, (r1, false), (&m.f_vv, true), 0.0, s1, [no, v, v])?;
        on.mm(2.0, (&m.jx, false), (&m.b_vo, true), 1.0, s1, [n, ov, q])?;
        on.mm(
            1.0,
            (&m.up, false),
            (&m.f_ov, false),
            1.0,
            s1,
            [n * ov, 1, ov],
        )?;
        on.mm(1.0, (&m.fx_ov, false), (&m.ut, false), 1.0, s1, [n, ov, ov])?;
        on.mm(
            1.0,
            (&m.zr, false),
            (&m.b_vv, true),
            1.0,
            s1,
            [no, v, v * q],
        )?;
        on.mm(-1.0, (&m.ox, false), (&m.zt, true), 1.0, s1, [no, v, o * q])?;
        on.perm(1.0, &m.tmp, &[0, 2, 1], 1.0, s1, &[n, o, v])?;
        // B̃ˣ_ai = Σ_c B̃_ac R_i^c − Σ_k R_k^a B̃_ki.
        on.mm(
            -1.0,
            (&m.rt, false),
            (&m.b_oo_t, false),
            0.0,
            &mut m.pq,
            [nv, o * q, o],
        )?;
        on.perm(1.0, &m.pq, &[0, 2, 1, 3], 1.0, &mut m.p, &[n, o, v, q])
    }

    /// Ŝ's terms over occupied-virtual pairs, into `s2`, which they begin:
    /// C2ˣ, D2ˣ, `(ai|bj)ˣ` and R1's through H.
    fn pairs(&mut self, gpu: Gpu<'_, '_>, n: usize, s2: &mut impl DeviceSliceMut<T>) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let ov = o * v;
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        let (native, paired) = ([n, o, o, v, v], [n, o, v, o, v]);
        // Σ_Q B̃ˣ_ki B̃_ac at [x, i, a, k, c].
        on.mm(
            1.0,
            (&m.ox, false),
            (&m.b_vv, true),
            0.0,
            &mut m.c,
            [n * o * o, v * v, q],
        )?;
        on.perm(1.0, &m.c, &DIRECT, 0.0, &mut m.kp, &paired)?;
        let all = [n * ov, ov, ov];
        on.mm(1.0, (&m.ep, false), (&m.x, true), 0.0, &mut m.c, all)?;
        on.mm(1.0, (&m.kp, false), (&m.et, false), 1.0, &mut m.c, all)?;
        on.perm(-1.0, &m.c, &SWAPPED, 0.0, s2, &native)?;
        on.mm(0.5, (&m.up, false), (&m.y, true), -0.5, &mut m.c, all)?;
        on.mm(-0.5, (&m.kp, false), (&m.ut, false), 1.0, &mut m.c, all)?;
        on.mm(
            1.0,
            (&m.p, false),
            (&m.vz, true),
            1.0,
            &mut m.c,
            [n * ov, ov, q],
        )?;
        on.perm(1.0, &m.c, &DIRECT, 1.0, s2, &native)?;
        on.mm(
            1.0,
            (&m.rt, false),
            (&m.h, false),
            0.0,
            &mut m.c,
            [n * v, o * ov, o],
        )?;
        on.perm(1.0, &m.c, &[0, 2, 3, 1, 4], 1.0, s2, &native)
    }

    /// Ŝ's terms through W and F′: B2ˣ and E2ˣ. W's and F′_oo's R2 terms and
    /// F′ˣ_vv's t2 term have the column between the gemm's axes, so each is
    /// one gemm a column.
    fn occupied(
        &mut self,
        gpu: Gpu<'_, '_>,
        n: usize,
        r2: &impl DeviceSlice<T>,
        s2: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        let (o, v, q, l2) = (self.cut.o, self.cut.v, self.cut.q, self.cut.l2());
        let (oo, vv) = (o * o, v * v);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        on.mm(
            1.0,
            (&m.ox, false),
            (&m.b_oo, true),
            0.0,
            &mut m.c,
            [n * oo, oo, q],
        )?;
        on.perm(1.0, &m.c, &DIRECT, 0.0, &mut m.kp, &[n, o, o, o, o])?;
        on.mm(
            0.5,
            (r2, false),
            (&m.g, true),
            1.0,
            &mut m.kp,
            [n * oo, oo, vv],
        )?;
        on.mm(
            1.0,
            (&m.kp, false),
            (&m.t2, false),
            1.0,
            s2,
            [n * oo, vv, oo],
        )?;
        on.mm(
            1.0,
            (r2, false),
            (&m.fp_vv, true),
            1.0,
            s2,
            [n * oo * v, v, v],
        )?;
        on.mm(
            -1.0,
            (&m.fx_oo, false),
            (&m.t2, false),
            1.0,
            s2,
            [n * o, o * vv, o],
        )?;
        for x in 0..n {
            let r = part(r2, x * l2, l2);
            let mut s = part_mut(s2, x * l2, l2);
            let fx = part(&m.fx_vv, x * vv, vv);
            on.mm(0.5, (&m.w, false), (&r, false), 1.0, &mut s, [oo, vv, oo])?;
            on.mm(
                -1.0,
                (&m.fp_oo, false),
                (&r, false),
                1.0,
                &mut s,
                [o, o * vv, o],
            )?;
            on.mm(
                1.0,
                (&m.t2, false),
                (&fx, true),
                1.0,
                &mut s,
                [oo * v, v, v],
            )?;
        }
        Ok(())
    }

    /// `½ Σ_cd R_ij^cd (ac|bd)~` into Ŝ, a tile a pair of virtual blocks
    /// `A ≥ B`, the one tile for every column; `P` gives `A < B`.
    fn ladder(
        &mut self,
        gpu: Gpu<'_, '_>,
        n: usize,
        r2: &impl DeviceSlice<T>,
        s2: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        let (o, v, q) = (self.cut.o, self.cut.v, self.cut.q);
        let (oo, vv, w) = (o * o, v * v, o);
        let on = On {
            gpu,
            meter: &self.meter,
        };
        let m = &mut self.on;
        let (mut at, mut moves) = (0, Vec::new());
        for a in (0..v).step_by(w) {
            let na = w.min(v - a);
            for b in (0..=a).step_by(w) {
                let nb = w.min(v - b);
                let rows = |x: usize, nx: usize| part(&m.b_vv, x * v * q, nx * v * q);
                let (ba, bb) = (rows(a, na), rows(b, nb));
                let extents = [na * v, nb * v, q];
                on.mm(1.0, (&ba, false), (&bb, true), 0.0, &mut m.up, extents)?;
                on.perm(1.0, &m.up, &[0, 2, 1, 3], 0.0, &mut m.ep, &[na, nb, v, v])?;
                let half = if a == b { 0.5 } else { 1.0 };
                let (slice, len) = ([n * oo, na * nb, vv], n * oo * na * nb);
                let mut to = part_mut(&mut m.kp, at, len);
                on.mm(half, (r2, false), (&m.ep, true), 0.0, &mut to, slice)?;
                let dims = [n, o, o, na, nb];
                let to = Block::of(&[n, o, o, v, v], &[0, 0, 0, a, b], &dims);
                moves.push((at, Block::whole(&dims), to));
                at += len;
            }
        }
        on.moves(1.0, &m.kp, 1.0, s2, &moves)
    }
}

impl Sigma<'_, f32> {
    /// Every block the amplitudes alone give, `from`'s cast.
    pub fn cast_from(&mut self, gpu: &GpuResources, from: &Sigma<'_, f64>) -> Status {
        macro_rules! each {
            ($($name:ident)*) => { $(cast(gpu, &from.on.$name, &mut self.on.$name)?;)* };
        }
        each!(b_oo b_vo b_ov b_vv b_oo_t b_ov_t t1 t2 g ut et x y vz zt w h);
        each!(f_ov f_vv f_oo fp_vv fp_oo);
        Ok(())
    }
}

/// `data` into the head of `to` through the pinned staging.
fn up<'l>(
    gpu: &GpuResources,
    staging: &mut Option<PinnedScratch<'l, f64>>,
    to: &mut impl DeviceSliceMut<f64>,
    data: &[f64],
) -> Status {
    let mut h = home(staging)?;
    h[..data.len()].copy_from_slice(data);
    let mut to = part_mut(to, 0, data.len());
    *staging = Some(gpu.stream().upload(&mut to, h)?.sync()?);
    Ok(())
}
