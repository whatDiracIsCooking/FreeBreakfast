//! Forms a coordinate's first-order densities over every GPU
//! (`docs/ccsd_hessian.md`, "The first-order quantities", "The Hessian").
//!
//! They are the tangent in t along `t^x`, D^(x) and Γ3^(x), and the blocks'
//! family `Γ3_rel[X] = Γ3[X] + Γ3z[X]` at a first-order X in B's slot, each
//! brought down to the host ([`coordinate`]), from the zeroth-order `B̃_vv`
//! and the ladder's rows a [`start`] forms once at t and λ.
//!
//! A coordinate runs six families in turn, each [`fan_out`] over every
//! GPU and each dealt as its phase deals it:
//!
//! 1. `t^x` up, and `B̃_vv`'s tangent along `t1^x` by the first-order
//!    dress at no first-order store;
//! 2. the ladder's first-order rows `lad_x` at that tangent and `t2^x`;
//! 3. D^(x) and Γ3^(x) by [`Tangent::run_share`];
//! 4. `𝒯(X)_vv` by the first-order dress along X alone;
//! 5. the ladder's rows at X, M against `𝒯(X)_vv`;
//! 6. `Γ3[X]` by [`DensityPhase::run_share`] over X's blocks, with no D,
//!    and on the host `Γ3z[X]` by [`separable`] over X's occupied blocks.
//!
//! The phases are cut from one grant beside the resident tensors
//! ([`Phases`]) and their spans laid into the caller's layouts, every
//! span on every GPU ([`layout`], [`Tenants`], [`OnGpu`]); the host
//! buffers are [`Work`] and the results', at [`lens`]. Written from the
//! safe wrappers alone.
//!
//! [`separable`]: crate::ccsd::relaxation::separable

#![forbid(unsafe_code)]

use std::sync::Mutex;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{ForkStream, GpuResources, part, part_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::turn_read;

use crate::ccsd::density::{DensityPhase, LadderSources, LadderTerm, Sources};
use crate::ccsd::dress::{Dressed, Ends, Undressed};
use crate::ccsd::hessian::density::{AlongT, Tangent};
use crate::ccsd::hessian::dress::{Direction, FirstOrderDress};
use crate::ccsd::iteration::{Cut, home};
use crate::ccsd::relaxation::separable;
use crate::ccsd::{Gpus, OrbitalCounts, Pinned, Share, Vector};

/// gpu0, where D^(x) lands.
const GPU0: usize = 0;

/// The three phases a coordinate runs, cut from one grant, the same on
/// every GPU.
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress: at `t1` for `B̃_vv`, along `t1^x` for its tangent, and
    /// along X for `𝒯(X)_vv`.
    pub dress: FirstOrderDress,
    /// The density phase: the ladder's rows and `Γ3[X]`.
    pub density: DensityPhase,
    /// The tangent in t.
    pub tangent: Tangent,
}

/// The resident spans on every GPU, into `l`: `[t2, t1]`, `[λ2, λ1]` and
/// `[t2^x, t1^x]`; and their bytes, at the 64-byte boundary the phases'
/// scratch begins at.
fn resident(cut: &Cut, l: &mut Layout) -> ([Span<f64>; 3], u64) {
    let spans = [
        l.span(cut.column()),
        l.span(cut.column()),
        l.span(cut.column()),
    ];
    (spans, l.bytes().next_multiple_of(64) as u64)
}

impl Phases {
    /// The fewest bytes of each GPU a coordinate runs at, laid from a
    /// 64-byte boundary: the resident tensors beside the largest of the
    /// three phases' leasts.
    ///
    /// ```
    /// use fb_cc::ccsd::hessian::store::{Phases, layout};
    /// use fb_cc::ccsd::iteration::Cut;
    /// use fb_core_gpu::budget::Layout;
    ///
    /// let cut = Cut::extents(30, (1, 3, 6)).unwrap();
    /// let least = Phases::least(&cut);
    /// let p = Phases::within(&cut, least).unwrap();
    /// assert_eq!(p.tangent.batch(), 1);
    /// let (mut device, mut pinned) = (Layout::new(), Layout::new());
    /// let _ = layout(&cut, &p, &mut device, &mut pinned);
    /// assert!(device.bytes() as u64 <= least);
    /// assert!(Phases::within(&cut, least - 1).is_err());
    /// ```
    #[must_use]
    pub fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases = (FirstOrderDress::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        ))
        .max(DensityPhase::least_bytes(q, f, o, v))
        .max(Tangent::least_bytes(q, f, o, v));
        let (_, resident) = resident(cut, &mut Layout::new());
        resident.saturating_add(phases as u64)
    }

    /// The three phases within `limit` bytes of each GPU, beside the
    /// resident tensors.
    ///
    /// # Errors
    /// A phase's refusal of a grant under its least, which the caller's
    /// `mem_budget` refuses first.
    pub fn within(cut: &Cut, limit: u64) -> Result<Self> {
        let (_, resident) = resident(cut, &mut Layout::new());
        let grant = limit.saturating_sub(resident);
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        Ok(Self {
            dress: FirstOrderDress::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                grant,
            )?,
            density: DensityPhase::new(q, f, o, v, grant)?,
            tangent: Tangent::new(q, f, o, v, grant)?,
        })
    }
}

/// The spans of [`layout`], every one on every GPU.
pub struct Tenants {
    amps: Span<f64>,
    lam: Span<f64>,
    amps_x: Span<f64>,
    phases: Span<f64>,
    h_amps: Span<f64>,
    h_lam: Span<f64>,
    h_dress: Span<f64>,
    h_stage: Span<f64>,
    h_land: Span<f64>,
}

/// Lays the tenants at `cut` and the phases `p` into the caller's `device`
/// and `pinned` layouts, from their next 64-byte boundaries.
///
/// They are the resident tensors and the phases' one scratch, then their
/// pinned ends. The device spans take [`Phases::least`]'s bytes at the least,
/// and at any limit `p` was cut within no more than it.
#[must_use]
pub fn layout(cut: &Cut, p: &Phases, device: &mut Layout, pinned: &mut Layout) -> Tenants {
    let ([amps, lam, amps_x], _) = resident(cut, device);
    let scratch = (p.dress.phase().device_len())
        .max(p.density.device_len())
        .max(p.tangent.device_len());
    let column = cut.column();
    Tenants {
        amps,
        lam,
        amps_x,
        phases: device.span(scratch),
        h_amps: pinned.span(column),
        h_lam: pinned.span(column),
        h_dress: pinned.span(p.dress.phase().staging_len()),
        h_stage: pinned.span(p.density.staging_len().max(p.tangent.staging_len())),
        h_land: pinned.span(p.density.landing_len().max(p.tangent.landing_len())),
    }
}

impl Tenants {
    /// GPU `k`'s tenants, carved from `scratch`.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>, k: usize) -> OnGpu<'l> {
        OnGpu {
            amps: scratch.device(k, self.amps),
            lam: scratch.device(k, self.lam),
            amps_x: scratch.device(k, self.amps_x),
            phases: scratch.device(k, self.phases),
            h_amps: Some(scratch.pinned(k, self.h_amps)),
            h_lam: Some(scratch.pinned(k, self.h_lam)),
            h_dress: Some(scratch.pinned(k, self.h_dress)),
            h_stage: Some(scratch.pinned(k, self.h_stage)),
            h_land: Some(scratch.pinned(k, self.h_land)),
        }
    }
}

/// One GPU's tenants, carved once.
pub struct OnGpu<'l> {
    /// `[t2, t1]`, the converged amplitudes.
    pub amps: DeviceScratch<'l, f64>,
    /// `[λ2, λ1]`, the converged multipliers.
    pub lam: DeviceScratch<'l, f64>,
    /// `[t2^x, t1^x]`, the coordinate's first-order amplitudes.
    pub amps_x: DeviceScratch<'l, f64>,
    /// The phases' one scratch.
    pub phases: DeviceScratch<'l, f64>,
    /// The amplitudes' host end, and the first-order amplitudes'.
    pub h_amps: Option<PinnedScratch<'l, f64>>,
    /// The multipliers' host end.
    pub h_lam: Option<PinnedScratch<'l, f64>>,
    /// The dress's staging.
    pub h_dress: Option<PinnedScratch<'l, f64>>,
    /// The density phase's and the tangent's staging.
    pub h_stage: Option<PinnedScratch<'l, f64>>,
    /// The density phase's and the tangent's landing.
    pub h_land: Option<PinnedScratch<'l, f64>>,
}

/// Holds the phases' host buffers, on the heap and charged by `mem_budget`.
///
/// They are the dress's slabs and shares, of which the coordinate reads the
/// virtual blocks alone; `B̃_vv` and the ladder's rows, the start's, read by
/// every coordinate; and a coordinate's first-order virtual block and ladder
/// rows, first along `t^x`, then at X.
pub struct Work {
    /// The dress's `oo` slab.
    pub oo: HeapBuf<f64>,
    /// The dress's `vo` slab.
    pub vo: HeapBuf<f64>,
    /// The dress's `ov` slab.
    pub ov: HeapBuf<f64>,
    /// `B̃_vv`, the start's.
    pub vv: HeapBuf<f64>,
    /// The dress batches' shares.
    pub shares: HeapBuf<f64>,
    /// `B̃_vv`'s tangent along `t1^x`, then `𝒯(X)_vv`.
    pub vv_x: HeapBuf<f64>,
    /// The ladder's part of Γ̃3_vv, the start's.
    pub lad: HeapBuf<f64>,
    /// The ladder's first-order rows, then its rows at X.
    pub lad_x: HeapBuf<f64>,
}

/// Every host buffer's length at `cut` and `p`: [`coordinate`]'s D^(x),
/// Γ3^(x) and `Γ3_rel[X]`, then [`Work`]'s in its fields' order.
#[must_use]
pub fn lens(cut: &Cut, p: &Phases) -> [usize; 11] {
    let [oo, vo, ov, vv, shares] = p.dress.phase().host_lens();
    let n = cut.f + cut.o + cut.v;
    let g3 = cut.q * n * n;
    [n * n, g3, g3, oo, vo, ov, vv, shares, vv, vv, vv]
}

/// What the [`start`] reads, on the host.
#[derive(Clone, Copy, Debug)]
pub struct Start<'a> {
    /// The MO store's blocks (`docs/memory.md`, "The MO store").
    pub store: [&'a [f64]; 3],
    /// The converged amplitudes, row-major, the doubles with the pair
    /// symmetry.
    pub t: Vector<&'a [f64]>,
    /// The converged multipliers, in the amplitudes' layouts.
    pub l: Vector<&'a [f64]>,
}

/// Runs the start, once at the converged amplitudes and multipliers.
///
/// On every GPU the amplitudes and the multipliers go up into `on`'s,
/// `B̃_vv` by the dress at `from.t`'s singles is gathered into `work.vv`, and
/// the ladder's rows into `work.lad` by virtual row block. `on` is the GPUs'
/// tenants of one [`layout`] at `cut` and `p`.
///
/// # Errors
/// A phase's or a copy's failure.
#[debug_requires(!gpus.guards.is_empty(), "the start runs on a device")]
#[debug_requires(
    eq!(gpus.rings.len(), gpus.guards.len()) && eq!(on.len(), gpus.guards.len()),
    "a ring stream and a GPU's tenants a GPU"
)]
#[debug_requires(
    eq!(from.t.singles.len(), cut.o * cut.v) && eq!(from.l.singles.len(), from.t.singles.len())
        && eq!(from.t.doubles.len(), cut.l2()) && eq!(from.l.doubles.len(), from.t.doubles.len()),
    "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
)]
pub fn start(
    cut: &Cut,
    p: &Phases,
    gpus: Gpus<'_, '_>,
    on: &mut [OnGpu<'_>],
    work: &mut Work,
    from: Start<'_>,
) -> Result<()> {
    let Gpus {
        guards: gpus,
        rings,
    } = gpus;
    let (store, t1, t2) = (from.store, from.t.singles, from.t.doubles);
    let (l1, l2) = (from.l.singles, from.l.doubles);
    let n = gpus.len();
    let len2 = cut.l2();
    let Work {
        oo,
        vo,
        ov,
        vv,
        shares,
        lad,
        ..
    } = work;
    {
        let dressed = Mutex::new(Dressed {
            oo: &mut oo[..],
            vo: &mut vo[..],
            ov: &mut ov[..],
            vv: &mut vv[..],
            shares: &mut shares[..],
        });
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(on.iter_mut())
            .collect();
        fan_out(items, |((gpu, ring), on)| {
            let mut h = home(&mut on.h_amps)?;
            h[..len2].copy_from_slice(t2);
            h[len2..].copy_from_slice(t1);
            let amps = gpu.stream().upload(&mut on.amps, h)?;
            let mut h = home(&mut on.h_lam)?;
            h[..len2].copy_from_slice(l2);
            h[len2..].copy_from_slice(l1);
            let lam = gpu.stream().upload(&mut on.lam, h)?;
            let dress = p.dress.phase();
            let mut s = part_mut(&mut on.phases, 0, dress.device_len());
            let back = dress.run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                home(&mut on.h_dress)?,
                Undressed { store, t1 },
                &mut s,
                Ends {
                    host: &dressed,
                    vv: None,
                },
            )?;
            on.h_dress = Some(back);
            let (h_amps, h_lam) = turn_read!(amps.join(lam)?)?;
            (on.h_amps, on.h_lam) = (Some(h_amps), Some(h_lam));
            Ok(())
        })?;
    }
    let b_vv: &[f64] = vv;
    let rows = p.density.deal_ladder(n, lad);
    let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
        .zip(rings)
        .zip(on.iter_mut())
        .zip(rows)
        .collect();
    fan_out(items, |(((gpu, ring), on), mut rows)| {
        let (staging, landing) = (p.density).run_ladder_share(
            Share {
                k: gpu.gpu(),
                n_gpus: n,
                gpu,
                ring,
            },
            Pinned {
                staging: home(&mut on.h_stage)?,
                landing: home(&mut on.h_land)?,
            },
            LadderSources {
                b_vv,
                t2: part(&on.amps, 0, len2),
                l2: part(&on.lam, 0, len2),
            },
            &mut on.phases,
            &mut rows,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    Ok(())
}

/// Every GPU's guard, ring stream and tenants, gpu0 first, and the phases
/// they run.
struct Devices<'a, 'g, 'r, 't> {
    /// The phases cut from the grant.
    p: &'a Phases,
    /// Every GPU's guard.
    gpus: &'a mut [&'g mut GpuResources],
    /// Every GPU's ring stream.
    rings: &'a [&'r ForkStream],
    /// Every GPU's tenants.
    on: &'a mut [OnGpu<'t>],
}

impl Devices<'_, '_, '_, '_> {
    /// Uploads `t^x` on every GPU and forms `B̃_vv`'s tangent along
    /// `t1^x` by the dress over `store` into `dressed`.
    fn dress_along(
        &mut self,
        len2: usize,
        store: [&[f64]; 3],
        t1: &[f64],
        t1x: &[f64],
        t2x: &[f64],
        dressed: Dressed<'_>,
    ) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        // t^x up, and B̃_vv's tangent along t1^x.
        let dressed = Mutex::new(dressed);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .collect();
        fan_out(items, |((gpu, ring), on)| {
            let mut h = home(&mut on.h_amps)?;
            h[..len2].copy_from_slice(t2x);
            h[len2..].copy_from_slice(t1x);
            let up = gpu.stream().upload(&mut on.amps_x, h)?;
            let mut s = part_mut(&mut on.phases, 0, p.dress.phase().device_len());
            let back = p.dress.run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                home(&mut on.h_dress)?,
                Undressed { store, t1 },
                Direction {
                    store: None,
                    t1: Some(t1x),
                },
                &mut s,
                Ends {
                    host: &dressed,
                    vv: None,
                },
            )?;
            on.h_dress = Some(back);
            on.h_amps = Some(turn_read!(up)?);
            Ok(())
        })?;
        Ok(())
    }

    /// Forms the ladder's first-order rows into `lad_x`, from `B̃_vv` and
    /// its tangent `b_vv_x`.
    fn ladder_along(
        &mut self,
        len2: usize,
        b_vv: &[f64],
        b_vv_x: &[f64],
        lad_x: &mut [f64],
    ) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        // The ladder's first-order rows.
        let rows = p.density.deal_ladder(n, lad_x);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .zip(rows)
            .collect();
        fan_out(items, |(((gpu, ring), on), mut rows)| {
            let (staging, landing) = (p.density).run_ladder_x_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: home(&mut on.h_stage)?,
                    landing: home(&mut on.h_land)?,
                },
                LadderSources {
                    b_vv: b_vv_x,
                    t2: part(&on.amps, 0, len2),
                    l2: part(&on.lam, 0, len2),
                },
                Some(LadderTerm {
                    b_vv,
                    t2: part(&on.amps_x, 0, len2),
                }),
                &mut on.phases,
                &mut rows,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        Ok(())
    }

    /// Forms D^(x) and Γ3^(x) by aux batch over `store` and the ladder's
    /// rows `lad` and `lad_x`: D^(x) from gpu0 into `d_x`, Γ3^(x) into
    /// `g3_x`.
    fn tangent(
        &mut self,
        cut: &Cut,
        store: [&[f64]; 3],
        lad: &[f64],
        lad_x: &[f64],
        d_x: &mut [f64],
        g3_x: &mut [f64],
    ) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        let (len2, ov) = (cut.l2(), cut.o * cut.v);
        // D^(x) and Γ3^(x) by aux batch, D^(x) from gpu0.
        let batches = p.tangent.deal_batches(n, g3_x);
        let mut d_end = Some(&mut d_x[..]);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .zip(batches)
            .map(|(((gpu, ring), on), tasks)| {
                let d = if gpu.gpu() == GPU0 {
                    d_end.take()
                } else {
                    None
                };
                (gpu, ring, on, tasks, d)
            })
            .collect();
        fan_out(items, |(gpu, ring, on, mut tasks, d)| {
            let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
            let (l2, l1) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
            let (t2x, t1x) = (part(&on.amps_x, 0, len2), part(&on.amps_x, len2, ov));
            let (staging, landing) = p.tangent.run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: home(&mut on.h_stage)?,
                    landing: home(&mut on.h_land)?,
                },
                AlongT {
                    from: Sources {
                        store,
                        lad,
                        t1,
                        t2,
                        l1,
                        l2,
                    },
                    lad_x,
                    t1x,
                    t2x,
                },
                &mut on.phases,
                d,
                &mut tasks,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        Ok(())
    }

    /// Forms 𝒯(X)_vv by the dress along the first-order store `first`
    /// alone, into `dressed`.
    fn dress_at(
        &mut self,
        store: [&[f64]; 3],
        first: [&[f64]; 3],
        t1: &[f64],
        dressed: Dressed<'_>,
    ) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        // 𝒯(X)_vv, by the dress along X alone.
        let dressed = Mutex::new(dressed);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .collect();
        fan_out(items, |((gpu, ring), on)| {
            let mut s = part_mut(&mut on.phases, 0, p.dress.phase().device_len());
            let back = p.dress.run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                home(&mut on.h_dress)?,
                Undressed { store, t1 },
                Direction {
                    store: Some(first),
                    t1: None,
                },
                &mut s,
                Ends {
                    host: &dressed,
                    vv: None,
                },
            )?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        Ok(())
    }

    /// Forms the ladder's rows at X into `lad_x`, from 𝒯(X)_vv `b_vv_x`.
    fn ladder_at(&mut self, len2: usize, b_vv_x: &[f64], lad_x: &mut [f64]) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        // The ladder's rows at X.
        let rows = p.density.deal_ladder(n, lad_x);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .zip(rows)
            .collect();
        fan_out(items, |(((gpu, ring), on), mut rows)| {
            let (staging, landing) = (p.density).run_ladder_x_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: home(&mut on.h_stage)?,
                    landing: home(&mut on.h_land)?,
                },
                LadderSources {
                    b_vv: b_vv_x,
                    t2: part(&on.amps, 0, len2),
                    l2: part(&on.lam, 0, len2),
                },
                None,
                &mut on.phases,
                &mut rows,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        Ok(())
    }

    /// Forms Γ3[X] by aux batch over the first-order store `first` and
    /// the ladder's rows at X `lad_x`, into `g3_rel`.
    fn batches_at(
        &mut self,
        cut: &Cut,
        first: [&[f64]; 3],
        lad_x: &[f64],
        g3_rel: &mut [f64],
    ) -> Status {
        let (p, n) = (self.p, self.gpus.len());
        let (len2, ov) = (cut.l2(), cut.o * cut.v);
        // Γ3[X] by aux batch, then Γ3z[X] on the host.
        let batches = p.density.deal_batches(n, g3_rel);
        let items: Vec<_> = (self.gpus.iter_mut().map(|g| &mut **g))
            .zip(self.rings)
            .zip(self.on.iter_mut())
            .zip(batches)
            .collect();
        fan_out(items, |(((gpu, ring), on), mut tasks)| {
            let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
            let (l2, l1) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
            let (staging, landing) = (p.density).run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: home(&mut on.h_stage)?,
                    landing: home(&mut on.h_land)?,
                },
                Sources {
                    store: first,
                    lad: lad_x,
                    t1,
                    t2,
                    l1,
                    l2,
                },
                &mut on.phases,
                None,
                &mut tasks,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        Ok(())
    }
}

/// What a [`coordinate`] reads, on the host.
#[derive(Clone, Copy, Debug)]
pub struct Coordinate<'a> {
    /// The MO store's blocks, the [`start`]'s.
    pub store: [&'a [f64]; 3],
    /// X, the first-order store, in the MO store's blocks.
    pub first: [&'a [f64]; 3],
    /// The start's singles `t1` again.
    pub t1: &'a [f64],
    /// `t1^x` and `t2^x`, in `t1`'s and `t2`'s layouts, `t2^x` with the
    /// pair symmetry.
    pub t_x: Vector<&'a [f64]>,
    /// The gradient's frozen-active block, `n_frz × n_act`.
    pub x: &'a [f64],
    /// The gradient's Z-vector, `n_vir × n_occ`.
    pub z: &'a [f64],
}

/// Where a [`coordinate`] leaves its first-order densities, on the host.
#[derive(Debug)]
pub struct Densities<'a> {
    /// D^(x), `n_mo × n_mo` row-major, from gpu0.
    pub d_x: &'a mut [f64],
    /// Γ3^(x), `n_aux × n_mo × n_mo` in aux rows, as the MO store's rows
    /// are.
    pub g3_x: &'a mut [f64],
    /// `Γ3_rel[X]`, in Γ3^(x)'s layout.
    pub g3_rel: &'a mut [f64],
}

/// Forms one coordinate's first-order densities over every GPU and brings
/// them down to the host.
///
/// It runs at the [`start`]'s t, λ, `B̃_vv` and ladder rows: along
/// `from.t_x`, D^(x) and Γ3^(x); at `from.first`, `Γ3[X]` into `to.g3_rel`,
/// then `Γ3z[X]` by `from.x` and `from.z` added there. Each family's tasks
/// are dealt `p mod n`, each slice of a result one task's, so the result is
/// the same on any GPU count. `gpus` and `on` are the start's.
///
/// # Errors
/// A phase's or a copy's failure.
#[debug_requires(!gpus.guards.is_empty(), "a coordinate runs on a device")]
#[debug_requires(
    eq!(gpus.rings.len(), gpus.guards.len()) && eq!(on.len(), gpus.guards.len()),
    "a ring stream and a GPU's tenants a GPU"
)]
#[debug_requires(
    eq!(from.t1.len(), cut.o * cut.v) && eq!(from.t_x.singles.len(), from.t1.len())
        && eq!(from.t_x.doubles.len(), cut.l2()),
    "t1 and t1^x are n_act × n_vir, t2^x n_act × n_act × n_vir × n_vir"
)]
#[debug_requires(
    eq!(from.x.len(), cut.f * cut.o) && eq!(from.z.len(), cut.v * (cut.f + cut.o)),
    "x is n_frz × n_act and z n_vir × n_occ"
)]
#[debug_requires(
    {
        let n = cut.f + cut.o + cut.v;
        to.d_x.len() == n * n && to.g3_x.len() == cut.q * n * n && to.g3_rel.len() == to.g3_x.len()
    },
    "D^(x) is n_mo × n_mo, Γ3^(x) and Γ3_rel[X] n_aux × n_mo × n_mo"
)]
pub fn coordinate(
    cut: &Cut,
    p: &Phases,
    gpus: Gpus<'_, '_>,
    on: &mut [OnGpu<'_>],
    work: &mut Work,
    from: Coordinate<'_>,
    to: Densities<'_>,
) -> Result<()> {
    let Coordinate {
        store,
        first,
        t1,
        t_x,
        x,
        z,
    } = from;
    let (t1x, t2x) = (t_x.singles, t_x.doubles);
    let Densities { d_x, g3_x, g3_rel } = to;
    let len2 = cut.l2();
    let Work {
        oo,
        vo,
        ov: b_ov,
        vv,
        shares,
        vv_x,
        lad,
        lad_x,
    } = work;
    let mut devices = Devices {
        p,
        gpus: gpus.guards,
        rings: gpus.rings,
        on,
    };
    let dressed = Dressed {
        oo: &mut oo[..],
        vo: &mut vo[..],
        ov: &mut b_ov[..],
        vv: &mut vv_x[..],
        shares: &mut shares[..],
    };
    devices.dress_along(len2, store, t1, t1x, t2x, dressed)?;
    devices.ladder_along(len2, vv, vv_x, lad_x)?;
    devices.tangent(cut, store, lad, lad_x, d_x, g3_x)?;
    let dressed = Dressed {
        oo: &mut oo[..],
        vo: &mut vo[..],
        ov: &mut b_ov[..],
        vv: &mut vv_x[..],
        shares: &mut shares[..],
    };
    devices.dress_at(store, first, t1, dressed)?;
    devices.ladder_at(len2, vv_x, lad_x)?;
    devices.batches_at(cut, first, lad_x, g3_rel)?;
    // Γ3z[X] on the host.
    separable(
        (cut.q, cut.f, cut.o, cut.v),
        (first[0], first[1]),
        (x, z),
        g3_rel,
    );
    Ok(())
}
