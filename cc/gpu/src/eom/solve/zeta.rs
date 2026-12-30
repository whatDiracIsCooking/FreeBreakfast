//! Forms the Λ residual's tangent in t at fixed λ, ζˣ = L_tt tˣ, over every
//! GPU on a started sigma ([`Sigma::zeta`]; `docs/ccsd_hessian.md`, "The
//! first-order quantities").
//!
//! It is summed as [`hessian::lambda`](crate::ccsd::hessian::lambda)'s module
//! doc says. Its own cut, apart from the sigma's so a solve that never asks
//! for ζ holds none of it: [`Phases`], with its least, laid into the caller's
//! layouts beside the sigma's on every GPU ([`Tenants::new`], [`OnGpu`]), and
//! its host buffers, [`Work`] at [`Work::lens`].

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span, widest_in,
};
use fb_core_gpu::device::{DeviceSlice, ForkStream, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::{scope, turn_read};

use super::GPU0;
use super::cut::OnGpu as SigmaOnGpu;
use super::sigma::{FirstOrder, Sigma};
use crate::ccsd::density::{DensityPhase, LadderSources, LadderTerm, Sources, TangentInT};
use crate::ccsd::hessian::lambda;
use crate::ccsd::iteration::{
    Cut, UP_F_OO, UP_F_OV, UP_F_VV, UP_OO, UP_OV, UP_VO, fill_fock, home, up_at,
};
use crate::ccsd::ladder::LadderPhase;
use crate::ccsd::lambda::LambdaPhase;
use crate::ccsd::residual::ResidualPhase;
use crate::ccsd::{Pinned, Share, Vector, Vv};

/// ζ's three phases, cut from one grant, the same on every GPU: g2's
/// rows, Λ2's mixed ladder over both exchanged slabs, and the density
/// phase, the ladder's part's tangent and g1's tangent in t.
///
/// ```
/// use fb_cc::ccsd::iteration::Cut;
/// use fb_cc::eom::solve::zeta::{Phases, Tenants};
/// use fb_core_gpu::budget::Layout;
///
/// let cut = Cut::extents(30, (1, 3, 6)).unwrap();
/// let least = Phases::least(&cut);
/// let p = Phases::within(&cut, least).unwrap();
/// let (mut device, mut pinned) = (Layout::new(), Layout::new());
/// let _ = Tenants::new(&cut, &p, &mut device, &mut pinned);
/// assert!(device.bytes() as u64 <= least);
/// assert!(Phases::within(&cut, least - 1).is_err());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// g2's rows, cut for the tangent.
    pub lambda: LambdaPhase,
    /// Λ2's ladder, over the rows of both exchanged slabs together.
    pub ladder: LadderPhase,
    /// The ladder's part's tangent and g1's.
    pub density: DensityPhase,
}

/// The resident spans on every GPU, in [`Tenants`]' order, into `l`:
/// `[λ2, λ1]`, `[t1, t1ˣ]`, uˣ, the zero `(ia|jb)ˣ`, `F′`'s blocks at Φᴿ
/// alone, and g2's rows along t2ˣ; and their bytes, at the 64-byte
/// boundary the phases' scratch begins at.
fn resident(cut: &Cut, l: &mut Layout) -> ([Span<f64>; 6], u64) {
    let (l2, column) = (cut.l2(), cut.column());
    let spans = [
        l.span(column),
        l.span(2 * cut.o * cut.v),
        l.span(l2),
        l.span(l2),
        l.span(cut.fock_len()),
        l.span(column),
    ];
    (spans, l.bytes().next_multiple_of(64) as u64)
}

impl Phases {
    /// The fewest bytes of each GPU ζ runs at, laid from a 64-byte
    /// boundary: the resident tensors beside the largest of the three
    /// phases' leasts, the density phase's at its g1 tangent's scratch.
    #[must_use]
    pub fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let density = DensityPhase::new(q, f, o, v, DensityPhase::least_bytes(q, f, o, v))
            .map_or(usize::MAX, |d| Self::density_bytes(&d));
        let phases = (LambdaPhase::tangent_bytes(q, o, v, 1, 1))
            .max(LadderPhase::least_bytes(2 * q, o, v))
            .max(density);
        let (_, resident) = resident(cut, &mut Layout::new());
        resident.saturating_add(phases as u64)
    }

    /// The three phases within `limit` bytes of each GPU, beside the
    /// resident tensors, each the widest its share of the grant holds.
    ///
    /// # Errors
    /// `InvalidConfig` for a limit under [`least`](Phases::least), naming
    /// both, which the caller's `mem_budget` refuses first.
    pub fn within(cut: &Cut, limit: u64) -> Result<Self> {
        let least = Self::least(cut);
        if limit < least {
            return Err(Error::config(format!(
                "ζ = L_tt tˣ takes at least {least} bytes of each GPU beside the sigma, over the \
                 {limit} granted"
            )));
        }
        let (_, resident) = resident(cut, &mut Layout::new());
        let grant = usize::try_from(limit - resident).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        // λ is ζ's resident tensor, which the Λ phase counts in its grant.
        let lambda_bytes = size_of::<f64>() * LambdaPhase::resident_len(o, v);
        let lambda = LambdaPhase::tangent(q, o, v, grant.saturating_add(lambda_bytes))?;
        let ladder = LadderPhase::new(2 * q, o, v, grant)?;
        // The widest density cut whose g1 tangent fits too.
        let fits = |bytes| {
            DensityPhase::new(q, f, o, v, bytes)
                .ok()
                .filter(|d| Self::density_bytes(d) <= grant)
        };
        let least = DensityPhase::least_bytes(q, f, o, v);
        let density = widest_in(least, grant.max(least), |bytes| fits(bytes).is_some())
            .and_then(fits)
            .ok_or_else(|| Error::config("ζ's density phase is past the grant at its least"))?;
        Ok(Self {
            lambda,
            ladder,
            density,
        })
    }

    /// The density phase's bytes, its own scratch or its g1 tangent's.
    fn density_bytes(d: &DensityPhase) -> usize {
        size_of::<f64>() * d.device_len().max(d.lambda_t_len())
    }

    /// The doubles of the one scratch the phases share: the largest's.
    fn scratch_len(&self) -> usize {
        (self.lambda.device_len())
            .max(self.ladder.device_len())
            .max(self.density.device_len())
            .max(self.density.lambda_t_len())
    }
}

/// ζ's spans, every one on every GPU ([`Tenants::new`]).
pub struct Tenants {
    lam: Span<f64>,
    singles: Span<f64>,
    u_x: Span<f64>,
    zero: Span<f64>,
    phi_x: Span<f64>,
    rows: Span<f64>,
    phases: Span<f64>,
    h_stage: Span<f64>,
    h_land: Span<f64>,
}

impl Tenants {
    /// ζ's tenants at `cut` and the phases `p`, laid into the caller's
    /// `device` and `pinned` layouts from their next 64-byte boundaries: the
    /// resident tensors and the phases' one scratch, then the phases' one
    /// staging and one landing. The device spans take [`Phases::least`]'s
    /// bytes at the least, and at any limit `p` was cut within no more than it.
    #[must_use]
    pub fn new(cut: &Cut, p: &Phases, device: &mut Layout, pinned: &mut Layout) -> Self {
        let ([lam, singles, u_x, zero, phi_x, rows], _) = resident(cut, device);
        let staging = (p.lambda.staging_len())
            .max(p.ladder.staging_len())
            .max(p.density.staging_len());
        let landing = p.ladder.landing_len().max(p.density.landing_len());
        Self {
            lam,
            singles,
            u_x,
            zero,
            phi_x,
            rows,
            phases: device.span(p.scratch_len()),
            h_stage: pinned.span(staging),
            h_land: pinned.span(landing),
        }
    }

    /// GPU `k`'s tenants, carved from `scratch`.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>, k: usize) -> OnGpu<'l> {
        OnGpu {
            lam: scratch.device(k, self.lam),
            singles: scratch.device(k, self.singles),
            u_x: scratch.device(k, self.u_x),
            zero: scratch.device(k, self.zero),
            phi_x: scratch.device(k, self.phi_x),
            rows: scratch.device(k, self.rows),
            phases: scratch.device(k, self.phases),
            h_stage: Some(scratch.pinned(k, self.h_stage)),
            h_land: Some(scratch.pinned(k, self.h_land)),
        }
    }
}

/// One GPU's tenants, carved once ([`Tenants::carve`]).
pub struct OnGpu<'l> {
    lam: DeviceScratch<'l, f64>,
    singles: DeviceScratch<'l, f64>,
    u_x: DeviceScratch<'l, f64>,
    zero: DeviceScratch<'l, f64>,
    phi_x: DeviceScratch<'l, f64>,
    rows: DeviceScratch<'l, f64>,
    phases: DeviceScratch<'l, f64>,
    h_stage: Option<PinnedScratch<'l, f64>>,
    h_land: Option<PinnedScratch<'l, f64>>,
}

/// Holds ζ's host buffers, on the heap and charged by a caller's budget.
///
/// They are the exchanged `B̃ˣ_vv` and `B̃_vv`, the ladder's part's tangent,
/// g1's shares, Λ2's ladder slices, g2's rows and the ladder's term gathered,
/// and zeros for the Fock blocks a term leaves out.
pub struct Work {
    slab_x: HeapBuf<f64>,
    slab: HeapBuf<f64>,
    lad_x: HeapBuf<f64>,
    g1: HeapBuf<f64>,
    slices: HeapBuf<f64>,
    rows: HeapBuf<f64>,
    ladder: HeapBuf<f64>,
    zeros: HeapBuf<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    #[must_use]
    pub fn lens(cut: &Cut, p: &Phases) -> [usize; 8] {
        let (vv, n) = (cut.vv_len(), cut.f + cut.o + cut.v);
        [
            vv,
            vv,
            vv,
            p.density.batch_tasks() * cut.o * cut.v,
            p.ladder.slices_len(),
            cut.column(),
            cut.l2(),
            n * n,
        ]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    #[must_use]
    pub fn budget(lens: [usize; 8], budget: &Budget<'_>) -> Self {
        let [slab_x, slab, lad_x, g1, slices, rows, ladder, zeros] = lens.map(|l| budget.heap(l));
        Self {
            slab_x,
            slab,
            lad_x,
            g1,
            slices,
            rows,
            ladder,
            zeros,
        }
    }
}

/// ζ's cut, every GPU's tenants at it, gpu0 first, and its host buffers.
pub struct Own<'a, 'l> {
    /// ζ's phases, the cut the tenants and the buffers were sized at.
    pub p: &'a Phases,
    /// Every GPU's tenants of ζ, gpu0 first.
    pub on: &'a mut [OnGpu<'l>],
    /// ζ's host buffers.
    pub work: &'a mut Work,
}

/// What [`Sigma::zeta`] reads on the host.
#[derive(Clone, Copy, Debug)]
pub struct Along<'a> {
    /// `B̃_vv`'s host slab, as the densities' start leaves it.
    pub vv: &'a [f64],
    /// The ladder's part, as the densities' start leaves it.
    pub lad: &'a [f64],
    /// The core Hamiltonian in the orbitals, `n_mo × n_mo` row-major.
    pub h: &'a [f64],
    /// The converged multipliers, in the amplitudes' layouts.
    pub l: Vector<&'a [f64]>,
    /// The direction tˣ, `[t2ˣ, t1ˣ]`.
    pub t_x: &'a [f64],
}

/// What a GPU's rows of ζ read beside its tenants.
struct Rows<'a> {
    cut: Cut,
    p: &'a Phases,
    /// `F̃ˣ`'s blocks with no Φ, `B̃ˣ_oo` and `B̃ˣ_vo`.
    first: FirstOrder<'a>,
    /// Zeros in F̃'s place, `n_mo × n_mo`.
    zeros: &'a [f64],
    /// Φᴿ on the host.
    phi_r: &'a [f64],
    /// `B̃_vv`'s host slab.
    vv: &'a [f64],
    /// `B̃ˣ_vv`'s host slab.
    vv_x: &'a [f64],
    /// `B̃_vv` with its virtual indices exchanged.
    slab: &'a [f64],
    /// `B̃ˣ_vv` with its virtual indices exchanged.
    slab_x: &'a [f64],
}

impl Sigma<'_, '_> {
    /// ζˣ = L_tt tˣ into `zeta` on the host, `[ζ2, ζ1]` in the
    /// amplitudes' `[t2, t1]` layout, after [`start`](Sigma::start), at
    /// the multipliers `from.l` along `from.t_x`, `[t2ˣ, t1ˣ]` with the
    /// pair symmetry. `own` is ζ's cut, every GPU's tenants of one
    /// [`Tenants::new`] at it, gpu0 first, and its host buffers;
    /// `from.vv` and `from.lad` are `B̃_vv` and the ladder's part at t and
    /// λ on the host, as
    /// [`store::start`](crate::ccsd::hessian::store::start) leaves them,
    /// and `from.h`'s Fock matrix is the sigma's `diag(ε)`. Every element
    /// of `zeta` is written; the sigma's next turn is unchanged.
    ///
    /// The sum is [`hessian::lambda`](crate::ccsd::hessian::lambda)'s:
    /// on every GPU t2ˣ in R2's place, uˣ, λ and `[t1, t1ˣ]` up; on gpu0
    /// Φᴿ, Φ at t2ˣ; the first-order dress along t1ˣ, `[B̃, x(t1ˣ)]` and
    /// F̃ˣ, into the host slabs ([`apply`](Sigma::apply)'s); on every GPU
    /// g2's rows by [`lambda::run_zeta_share`] at `F̃ˣ`'s blocks and Φᴿ's
    /// apart, the undressed `(ia|jb)ˣ` and `Bˣ_ov` zero, Λ2's mixed ladder
    /// over the exchanged slabs and the ladder's part's tangent along
    /// tˣ, every GPU's rows down; then g1's tangent in t at the gathered
    /// ladder parts; and on the host the rows, slices and g1's shares
    /// gathered by task, `ζ2 = t̄^lad + Ŝ^Λˣ + P Ŝ^Λˣ`.
    ///
    /// # Errors
    /// A phase's, a copy's or a contraction's failure.
    #[debug_requires(
        eq!(rings.len(), self.n) && eq!(own.on.len(), self.n),
        "a ring stream and ζ's tenants a GPU"
    )]
    #[debug_requires(
        eq!(from.vv.len(), self.cut.vv_len()) && eq!(from.lad.len(), self.cut.vv_len()),
        "B̃_vv and the ladder's part are n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        {
            let n = self.cut.f + self.cut.o + self.cut.v;
            from.h.len() == n * n
        },
        "h is n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(from.l.singles.len(), self.cut.o * self.cut.v)
            && eq!(from.l.doubles.len(), self.cut.l2())
            && eq!(from.t_x.len(), self.cut.column())
            && eq!(zeta.len(), self.cut.column()),
        "λ1 is o v, λ2 o² v², tˣ and ζ o² v² + o v"
    )]
    pub fn zeta(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        mut own: Own<'_, '_>,
        from: Along<'_>,
        zeta: &mut [f64],
    ) -> Status {
        let Along {
            vv,
            lad,
            h,
            l: Vector {
                singles: l1,
                doubles: l2,
            },
            t_x,
        } = from;
        let c = self.cut;
        let t1x = &t_x[c.l2()..];
        let stage = scope!("up");
        let residual = ResidualPhase::new(c.q, c.o, c.v, usize::MAX)?;
        self.tangent_up(held, own.on, &residual, l1, l2, t_x)?;
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))?;
        self.phi_at_tangent(held)?;
        // The first-order dress along t1ˣ, its slabs on the host.
        self.dress_along(held, rings, t1x, false)?;
        self.rows(held, rings, &mut own, vv)?;
        self.singles(held, rings, &mut own, lad, h)?;
        self.gathered(&mut own, &residual, zeta)
    }

    /// On every GPU t2ˣ in R2's place, λ and the singles up, uˣ, and the
    /// zero `(ia|jb)ˣ`: [`zeta`](Sigma::zeta)'s first stage.
    fn tangent_up(
        &mut self,
        held: &mut Held<'_>,
        on: &mut [OnGpu<'_>],
        residual: &ResidualPhase,
        l1: &[f64],
        l2: &[f64],
        t_x: &[f64],
    ) -> Status {
        let c = self.cut;
        let (len2, column, ov) = (c.l2(), c.column(), c.o * c.v);
        let (t2x, t1x) = t_x.split_at(len2);
        let t1 = self.t1;
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(self.gpus.iter_mut())
            .zip(on.iter_mut())
            .collect();
        fan_out(items, |((gpu, s), z)| {
            let mut staged = home(&mut s.h_amps)?;
            staged[..len2].copy_from_slice(t2x);
            let amps = gpu.stream().upload(&mut s.r2, staged)?;
            let mut staged = home(&mut s.h_out)?;
            staged[..len2].copy_from_slice(l2);
            staged[len2..column].copy_from_slice(l1);
            let lam = gpu.stream().upload(&mut z.lam, staged)?;
            let mut staged = home(&mut s.h_up)?;
            staged[..ov].copy_from_slice(t1);
            staged[ov..2 * ov].copy_from_slice(t1x);
            let singles = gpu.stream().upload(&mut z.singles, staged)?;
            gpu.stream().zero(&mut z.zero)?;
            residual.form_u(gpu, &s.r2, &mut z.u_x)?;
            let ((h_amps, h_out), h_up) = turn_read!(amps.join(lam)?.join(singles)?)?;
            (s.h_amps, s.h_out, s.h_up) = (Some(h_amps), Some(h_out), Some(h_up));
            Ok(())
        })?;
        Ok(())
    }

    /// On gpu0 Φᴿ at t2ˣ, down: [`zeta`](Sigma::zeta)'s second stage.
    fn phi_at_tangent(&mut self, held: &mut Held<'_>) -> Status {
        let (c, sp) = (self.cut, self.p);
        let stage = scope!("phi");
        let gpu = held.gpu(GPU0);
        let (s, zero) = (&mut self.gpus[GPU0], &mut self.zero);
        {
            let (mut vv, mut oo) = split_at_mut(&mut zero.phi, c.v * c.v);
            let mut scratch = part_mut(&mut s.phases, 0, sp.right.device_len());
            sp.right
                .phi(gpu, &s.g, &s.r2, &mut vv, &mut oo, &mut scratch)?;
        }
        let down = gpu.stream().download(home(&mut zero.h_phi)?, &zero.phi)?;
        zero.h_phi = Some(turn_read!(down)?);
        stage.end([gpu.stream()])
    }

    /// On every GPU g2's rows, Λ2's ladder and the ladder part's tangent,
    /// over `vv`, `B̃_vv` on the host: [`zeta`](Sigma::zeta)'s fourth stage.
    fn rows(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        own: &mut Own<'_, '_>,
        vv: &[f64],
    ) -> Status {
        let (c, n, p) = (self.cut, self.n, own.p);
        let stage = scope!("rows");
        let Work {
            slab_x,
            slab,
            lad_x,
            slices,
            zeros,
            ..
        } = &mut *own.work;
        zeros.fill(0.0);
        let (vv_x, oo_x, vo_x, fock_x) = (
            &self.work.vv_x[..],
            &self.work.oo_x[..],
            &self.work.vo_x[..],
            &self.work.fock_x[..],
        );
        p.lambda.exchange(vv_x, slab_x);
        p.lambda.exchange(vv, slab);
        let (slab_x, slab, zeros): (&[f64], &[f64], &[f64]) = (slab_x, slab, zeros);
        let phi_r = (self.zero.h_phi.as_deref())
            .ok_or_else(|| Error::config("the eom sigma's Φᴿ is held by a copy"))?;
        let rows = Rows {
            cut: c,
            p,
            first: FirstOrder {
                fock_x,
                phi: &zeros[..c.v * c.v + c.o * c.o],
                oo_x,
                vo_x,
            },
            zeros,
            phi_r,
            vv,
            vv_x,
            slab,
            slab_x,
        };
        let dealt = p.ladder.deal(n, slices);
        let parts = p.density.deal_ladder(n, lad_x);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .zip(own.on.iter_mut())
            .zip(dealt)
            .zip(parts)
            .collect();
        fan_out(items, |(((((gpu, its), s), z), tasks), parts)| {
            let share = Share {
                k: gpu.gpu(),
                n_gpus: n,
                gpu,
                ring: its,
            };
            rows.on(&share, s, z, tasks, parts)
        })?;
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))
    }

    /// On every GPU g1's tangent in t, at the gathered ladder parts, `lad`
    /// the ladder's part at t and λ and `h` the core Hamiltonian in the
    /// orbitals: [`zeta`](Sigma::zeta)'s fifth stage.
    fn singles(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        own: &mut Own<'_, '_>,
        lad: &[f64],
        h: &[f64],
    ) -> Status {
        let (c, n, p) = (self.cut, self.n, own.p);
        let (len2, ov) = (c.l2(), c.o * c.v);
        let stage = scope!("singles");
        let Work { lad_x, g1, .. } = &mut *own.work;
        let (lad_x, store): (&[f64], _) = (lad_x, self.store);
        let tasks = p.density.deal_lambda(n, g1);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .zip(own.on.iter_mut())
            .zip(tasks)
            .collect();
        fan_out(items, |((((gpu, its), s), z), mut tasks)| {
            let (t1, t1x) = (part(&z.singles, 0, ov), part(&z.singles, ov, ov));
            let (l2, l1) = (part(&z.lam, 0, len2), part(&z.lam, len2, ov));
            let mut scratch = part_mut(&mut z.phases, 0, p.density.lambda_t_len());
            let (staging, landing) = p.density.run_lambda_t_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring: its,
                },
                Pinned {
                    staging: home(&mut z.h_stage)?,
                    landing: home(&mut z.h_land)?,
                },
                Sources {
                    store,
                    lad,
                    t1,
                    t2: part(&s.t2, 0, s.t2.len()),
                    l1,
                    l2,
                },
                TangentInT {
                    h,
                    lad_x,
                    t1x,
                    t2x: part(&s.r2, 0, s.r2.len()),
                },
                &mut scratch,
                &mut tasks,
            )?;
            (z.h_stage, z.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))
    }

    /// On the host every share placed by task, then ζ into `zeta`:
    /// [`zeta`](Sigma::zeta)'s last stage.
    fn gathered(
        &self,
        own: &mut Own<'_, '_>,
        residual: &ResidualPhase,
        zeta: &mut [f64],
    ) -> Status {
        let (p, len2, column) = (own.p, self.cut.l2(), self.cut.column());
        let Work {
            g1,
            slices,
            rows,
            ladder,
            ..
        } = &mut *own.work;
        let shares: Option<Vec<&[f64]>> = (self.gpus.iter())
            .map(|s| s.h_out.as_deref().map(|h| &h[..column]))
            .collect();
        let shares =
            shares.ok_or_else(|| Error::config("the eom sigma's results are held by a copy"))?;
        rows.fill(0.0);
        p.lambda.gather(&shares, rows);
        p.ladder.gather(slices, ladder);
        residual.omega(ladder, rows, zeta);
        p.density.gather_lambda(g1, &mut zeta[len2..]);
        Ok(())
    }
}

impl Rows<'_> {
    /// One GPU's rows of ζ: `F̃ˣ`'s blocks, `B̃ˣ_oo` and `B̃ˣ_vo` up, `Bˣ_ov`
    /// zero, and Φᴿ's blocks alone apart; g2's rows, Λ2's mixed ladder into
    /// `tasks` and the ladder part's tangent into `parts`; the rows down.
    fn on(
        &self,
        share: &Share<'_>,
        s: &mut SigmaOnGpu<'_>,
        z: &mut OnGpu<'_>,
        mut tasks: Vec<&mut [f64]>,
        mut parts: Vec<&mut [f64]>,
    ) -> Status {
        let (c, p, gpu) = (&self.cut, self.p, share.gpu);
        let (len2, ov, at) = (c.l2(), c.o * c.v, up_at(c));
        let (vv, vv_x) = (self.vv, self.vv_x);
        let mut up = home(&mut s.h_up_x)?;
        up.fill(0.0);
        self.first.fill(c, &mut up);
        let up = gpu.stream().upload(&mut s.up_x, up)?;
        let mut alone = home(&mut s.h_up)?;
        fill_fock(c, self.zeros, self.phi_r, &mut alone);
        let alone = gpu.stream().upload(&mut z.phi_x, alone)?;
        let block = |i: usize| part(&s.up, at[i].0, at[i].1);
        let block_x = |i: usize| part(&s.up_x, at[i].0, at[i].1);
        let phi_x = |i: usize| part(&z.phi_x, at[i].0, at[i].1);
        let (l2, l1) = (part(&z.lam, 0, len2), part(&z.lam, len2, ov));
        let g_x = part(&z.zero, 0, len2);
        let mut scratch = part_mut(&mut z.phases, 0, p.lambda.device_len());
        let staging = lambda::run_zeta_share(
            &p.lambda,
            *share,
            home(&mut z.h_stage)?,
            &lambda::Zeta {
                integrals: lambda::AlongIntegrals {
                    vv: [vv, vv_x],
                    t: lambda::Doubles {
                        t2: part(&s.t2, 0, s.t2.len()),
                        u: part(&s.u, 0, s.u.len()),
                    },
                    l: Vector {
                        singles: l1,
                        doubles: l2,
                    },
                    blocks: lambda::Blocks {
                        oo: block(UP_OO),
                        ov: block(UP_OV),
                        vo: block(UP_VO),
                    },
                    g_x,
                    blocks_x: lambda::Blocks {
                        oo: block_x(UP_OO),
                        ov: block_x(UP_OV),
                        vo: block_x(UP_VO),
                    },
                    f_ov: block_x(UP_F_OV),
                    fp_oo: block_x(UP_F_OO),
                    fp_vv: block_x(UP_F_VV),
                },
                t_x: lambda::Doubles {
                    t2: part(&s.r2, 0, s.r2.len()),
                    u: part(&z.u_x, 0, z.u_x.len()),
                },
                g: part(&s.g, 0, s.g.len()),
                phi_oo: phi_x(UP_F_OO),
                phi_vv: phi_x(UP_F_VV),
            },
            &mut scratch,
            &mut z.rows,
            &mut s.out,
        )?;
        let mut scratch = part_mut(&mut z.phases, 0, p.ladder.device_len());
        let Pinned { staging, landing } = p.ladder.run_mixed_share(
            *share,
            Pinned {
                staging,
                landing: home(&mut z.h_land)?,
            },
            [Vv::Host(self.slab_x), Vv::Host(self.slab)],
            &l2,
            &mut scratch,
            &mut tasks,
        )?;
        let mut scratch = part_mut(&mut z.phases, 0, p.density.device_len());
        let (staging, landing) = p.density.run_ladder_x_share(
            *share,
            Pinned { staging, landing },
            LadderSources {
                b_vv: vv_x,
                t2: part(&s.t2, 0, s.t2.len()),
                l2,
            },
            Some(LadderTerm {
                b_vv: vv,
                t2: part(&s.r2, 0, len2),
            }),
            &mut scratch,
            &mut parts,
        )?;
        (z.h_stage, z.h_land) = (Some(staging), Some(landing));
        let down = gpu.stream().download(home(&mut s.h_out)?, &s.out)?;
        let ((h_out, h_up_x), h_up) = turn_read!(down.join(up)?.join(alone)?)?;
        (s.h_out, s.h_up_x, s.h_up) = (Some(h_out), Some(h_up_x), Some(h_up));
        Ok(())
    }
}
