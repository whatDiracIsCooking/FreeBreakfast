//! The cubic's explicit pass across every GPU: [`EriManager::cubic`],
//! E3's three-centre part `Σ Γ d³(mn|P)/dR_x dR_y dR_z` at the Γ of a
//! caller's store and Coulomb pairs, the gradient pass's second pass at
//! `ssd3eri3` as the Hessian's explicit pass is at `ssd2eri3`
//! (`docs/cubic.md`, "The passes", item 1); its scratch, with the device
//! accumulator, and [`EriManager::cubic_reach`], the cubic kernels'
//! reach.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::{DeviceScratch, Lease, LockId, ManagerId, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part};
use fb_core_gpu::flow::{Held, fan_out};
use fb_integrals_sys::{
    FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM, FB_THREE_CENTER_CUBIC_MAX_MOMENTUM,
};

use super::gradient::{
    Carved, Columns, CoulombPair, GpuRecords, Kernel, OneStore, PassGpu, Plan, Records,
    ResidentScratch, Space, Store, Terms, copies_of, copy_parts, records, three_center,
};
use super::layout::{ScratchLayout, scratch_layout_past, share};
use super::manager::GpuState;
use super::{EriDims, EriManager, GPU0};
use crate::records::BraRecords;

/// Where the cubic's explicit pass ([`EriManager::cubic`]) leaves its
/// terms, on the host: the caller's slices, which the pass only writes.
pub struct CubicInto<'a> {
    /// `Σ Γ d³(mn|P)/dR_x dR_y dR_z`, `(3 n_atom)³` at
    /// `(x 3 n_atom + y) 3 n_atom + z` with `x = 3 A + k`, hartree/bohr³,
    /// symmetric under every permutation of its indices: over `Γᴶ + Γᴷ`,
    /// or over `Γᴶ` alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// Exchange's term apart, as above: a second `ssd3eri3` launch per
    /// class over the same cells into a second accumulator.
    pub exchange: Option<&'a mut [f64]>,
    /// The Hessian's explicit term at the same Γ, `Σ Γ d²(mn|P)/dR_x dR_y`
    /// over `Γᴶ + Γᴷ`, `3 n_atom × 3 n_atom` at `x 3 n_atom + y`,
    /// hartree/bohr²: the pass again at `ssd2eri3`, over the same cells. It
    /// is what the cubic term is the derivative of at fixed Γ.
    pub hessian: Option<&'a mut [f64]>,
}

/// The pass's resident scratch on each GPU, in the caller's lease past
/// another tenant's bytes: the records the build's scratch holds
/// (`scratch_layout_past`), then each Coulomb pair's fitted vector and the
/// accumulators, the cubic's two terms and the Hessian's two, each with its
/// host end.
struct CubicScratch {
    base: ScratchLayout,
    dv: Span<f64>,
    t: Span<f64>,
    h: Span<f64>,
    h_dv: Span<f64>,
    h_t: Span<f64>,
    h_h: Span<f64>,
}

fn cubic_scratch(d: &EriDims, n_atom: usize, pairs: usize, past: (usize, usize)) -> CubicScratch {
    let mut base = scratch_layout_past(d, past);
    let q = d.n_aux;
    let (tl, hl) = (
        2 * Kernel::Cubic.len(n_atom),
        2 * Kernel::Hessian.len(n_atom),
    );
    let (dv, t, h) = (
        base.device.span(pairs * q),
        base.device.span(tl),
        base.device.span(hl),
    );
    let (h_dv, h_t, h_h) = (
        base.pinned.span(pairs * q),
        base.pinned.span(tl),
        base.pinned.span(hl),
    );
    CubicScratch {
        base,
        dv,
        t,
        h,
        h_dv,
        h_t,
        h_h,
    }
}

/// One GPU's part of the pass: its records, formed once on its stream,
/// and its tenants of the caller's scratch, carved by the first pass.
pub(super) struct OnGpu<'s> {
    bra: BraRecords<'s>,
    aux_dev: DeviceScratch<'s, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    dv: DeviceScratch<'s, f64>,
    t: DeviceScratch<'s, f64>,
    h: DeviceScratch<'s, f64>,
    h_dv: Option<PinnedScratch<'s, f64>>,
    h_t: Option<PinnedScratch<'s, f64>>,
    h_h: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records, on its stream, and its tenants, in `scratch`'s
    /// regions of `g` past `past`, at `pairs` Coulomb pairs.
    fn carve(
        d: &EriDims,
        bases: (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        (scratch, past): (&'s Lease<'_>, (usize, usize)),
        pairs: usize,
    ) -> Result<Self> {
        let g = gpu.gpu();
        let sl = cubic_scratch(d, bases.0.natoms() as usize, pairs, past);
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = records(d, bases.into(), threshold, gpu, scratch, sl.base)?;
        Ok(OnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            dv: scratch.device(g, sl.dv),
            t: scratch.device(g, sl.t),
            h: scratch.device(g, sl.h),
            h_dv: Some(scratch.pinned(g, sl.h_dv)),
            h_t: Some(scratch.pinned(g, sl.h_t)),
            h_h: Some(scratch.pinned(g, sl.h_h)),
        })
    }

    /// A pass's start on GPU `gpu`: its accumulators zeroed, and each of
    /// `coulomb`'s fitted vectors, `n_aux` each, in the host end they go
    /// up from.
    ///
    /// # Panics
    /// If the tenants were carved at another count of Coulomb pairs.
    #[expect(
        clippy::panic_in_result_fn,
        reason = "scratch carved at another count is a caller's bug, named under Panics, and no outcome of the pass"
    )]
    fn prepare(&mut self, gpu: &GpuResources, coulomb: &[CoulombPair<'_>], q: usize) -> Status {
        let h_dv = self
            .h_dv
            .as_mut()
            .expect("the fitted vectors' host end is home");
        assert_eq!(
            h_dv.len(),
            q * coulomb.len(),
            "the resident scratch was carved by a pass at another count of Coulomb pairs"
        );
        for (to, (from, _)) in h_dv.chunks_mut(q).zip(coulomb) {
            to.copy_from_slice(from);
        }
        gpu.stream().zero(&mut self.t)?;
        gpu.stream().zero(&mut self.h)
    }
}

impl EriManager {
    /// The derivative kernels' reach at third order, the cubic's arm of
    /// [`Self::derivatives_reach`]: refuse bases past the `ssd3eri3`
    /// table, before any launch, an orbital shell past g or an aux shell
    /// past l = 8 (`FB_THREE_CENTER_CUBIC_MAX_MOMENTUM`,
    /// `FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM`), the same reach as
    /// [`Self::derivatives_reach`]'s, so every basis it passes has a
    /// gradient and a Hessian too. [`Self::cubic`] asks it
    /// first, and a cubic plan's setup asks it too, so a plan refuses what
    /// the pass would after the Hessian.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let dims = |xyz: &str, (orbital, aux): (&str, &str)| {
    ///     let molecule = fb_io::xyz::parse_xyz(xyz, 0, 1).unwrap();
    ///     let place = |stamp: fb_basis::BasisStamp| {
    ///         stamp.primitive_normalized().place(&molecule).unwrap()
    ///     };
    ///     let basis = place(fb_io::basis::resolve_basis(orbital).unwrap());
    ///     let aux = place(fb_io::basis::resolve_aux_basis(aux).unwrap());
    ///     EriDims::count(&basis, Some(&aux))
    /// };
    /// // O's shells: through f in cc-pVTZ, its acCD set's through l = 6.
    /// let water = dims("1\n\nO 0 0 0\n", ("cc-pvtz", "cc-pvtz-accd-6-6"));
    /// assert!(EriManager::cubic_reach(&water).is_ok());
    /// // Zn's: through g, its acCD set's through l = 8, the top of both.
    /// let zinc = dims("1\n\nZn 0 0 0\n", ("cc-pvtz", "cc-pvtz-accd-6-6"));
    /// assert!(EriManager::cubic_reach(&zinc).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming the momentum, for an orbital shell past g or
    /// an aux shell past l = 8.
    pub fn cubic_reach(dims: &EriDims) -> Status {
        let lb = dims.classes.iter().map(|c| c.lb).max().unwrap_or(0);
        if lb > FB_THREE_CENTER_CUBIC_MAX_MOMENTUM {
            return Err(Error::unsupported(format!(
                "eri: the density-fitted cubic force constants have kernels for orbital shells \
                 up to l = {FB_THREE_CENTER_CUBIC_MAX_MOMENTUM}, and the basis has one of \
                 l = {lb}"
            )));
        }
        let lp = dims.aux_shells_of_l.len().saturating_sub(1);
        if lp > FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM as usize {
            return Err(Error::unsupported(format!(
                "eri: the density-fitted cubic force constants have kernels for aux shells up \
                 to l = {FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM}, and the aux basis has one of \
                 l = {lp}"
            )));
        }
        Ok(())
    }

    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with [`Self::cubic`]'s resident scratch, for a molecule of
    /// `n_atom` atoms and `pairs` Coulomb pairs: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::cubic`] a [`ResidentScratch`] of at the same `past`, as
    /// [`Self::hessian_scratch`] is. It holds the bra and aux records (the
    /// build's scratch, formed again), each pair's fitted vector and the
    /// device accumulators, the cubic's `2 (3 n_atom)³` and the Hessian's
    /// `2 (3 n_atom)²`, each with its host end: nothing that grows with
    /// the store's k columns, whose rows are tenants of the ERI buffer.
    #[must_use]
    pub fn cubic_scratch(
        dims: &EriDims,
        n_atom: usize,
        pairs: usize,
        past: (usize, usize),
    ) -> (usize, usize) {
        let s = cubic_scratch(dims, n_atom, pairs, past);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// E3's three-centre part, the gradient's three-center weight at the
    /// third-derivative integrals (`docs/cubic.md`, "The equations"), over
    /// a caller's store of `n_occ` by `k` orbitals and a list of Coulomb
    /// pairs, the Γ [`Self::hessian`]'s explicit pass takes,
    ///
    /// ```text
    /// Σ Γ d³(mn|P)/dR_x dR_y dR_z,    Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// `store` ([`Store`]) is S, L, R and s and each of `coulomb` a fitted
    /// vector against a density, as [`Self::hessian`] takes them. The DF-RHF
    /// cubic is the case `k = n_occ`, `L = R = C`, S the fitted occupied
    /// pairs [`Self::gradient`] leaves at one factor, s = −1 and one pair
    /// `(d, D)`, `D = 2 C Cᵀ` and `d = 2 Σ_i c_ii`. `scratch` holds the
    /// pass's tenants of the step's lease, carved by the first pass made
    /// with it: the step's regions on every GPU hold
    /// [`Self::cubic_scratch`]'s bytes at `coulomb`'s count and at the
    /// scratch's `past`. It takes no lock: the GPU guards and the
    /// manager's come in `held`, as for [`Self::build_jk`]; `dims` and
    /// `bases` are the ones the manager was made and built for. It writes
    /// `into` and keeps nothing of the caller's.
    ///
    /// # The pass
    ///
    /// [`Self::hessian`]'s explicit pass at the third-derivative kernel,
    /// cut the same: aux batches of whole aux shells, at most the width the
    /// ERI buffer and its staging hold, every GPU over its run of them, the
    /// `g`-th of `n` equal runs, so [`Self::three_center_least`] and
    /// [`Self::three_center_fits`] at the same store and pairs are its
    /// least and the plan's question; the accumulators are the scratch's.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On
    ///    several GPUs each density and the two factors cross from gpu0
    ///    through the host; the fitted vectors go up to every GPU from
    ///    its host end.
    /// 1. **Each batch**: its rows of S up, Γ by gemms, spherical as built,
    ///    then `ssd3eri3`, one launch per class and aux momentum, its cells
    ///    cut toward the Hessian's target, adding every ordering of each
    ///    cell's components into the GPU's accumulator, or with
    ///    `into.exchange` the pairs' Γᴶ and the store's Γᴷ each into its
    ///    own. With `into.hessian`, the same again at `ssd2eri3`.
    /// 2. **The sums.** Every GPU's accumulators come down once and are
    ///    summed on the host in GPU order.
    ///
    /// The term does not depend on the batches or the GPU count but for the
    /// order of the kernels' atomic adds and of the sums over the GPUs.
    /// **The screen.** The cells skip the shell pairs B's build dropped,
    /// as the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`. `Unsupported`, before anything is launched, for an
    /// orbital shell past g or an aux shell past l = 8
    /// ([`Self::cubic_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, coulomb.len()), "at least one Coulomb pair")]
    #[debug_requires(
        coulomb.iter().all(|(d, density)| {
            d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
        }),
        "each pair is n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.slab.len() * dims.n_ao * dims.n_ao, dims.n_aux * store.left.len() * store.right.len()),
        "the store is n_aux × n_occ × k"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), Kernel::Cubic.len(bases.0.natoms() as usize))
            && into.exchange.as_ref().is_none_or(|t| {
                t.len() == Kernel::Cubic.len(bases.0.natoms() as usize)
            })
            && into.hessian.as_ref().is_none_or(|h| {
                h.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
            }),
        "each term is (3 n_atom)³, the Hessian 3 n_atom × 3 n_atom"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "the carve, the copies, the pass and the sums in order, over one set of tenants"
    )]
    pub fn cubic(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        into: CubicInto<'_>,
    ) -> Status {
        let d = dims;
        Self::cubic_reach(d)?;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let shape = Columns {
            left: left.len() / d.n_ao,
            right: right.len() / d.n_ao,
        };
        let n_atom = bases.0.natoms() as usize;
        let (tl, hl) = (Kernel::Cubic.len(n_atom), Kernel::Hessian.len(n_atom));
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records and tenants on every GPU, carved by the first pass;
        // then the accumulators zeroed and each pair's fitted vector in
        // its host end.
        let threshold = self.threshold;
        let stage = fb_core_gpu::scope!("records");
        let (lease, past, carved) = scratch.parts("cubic", |c| matches!(c, Carved::Cubic(_)));
        if matches!(carved, Carved::Nothing) {
            let pairs = coulomb.len();
            *carved = Carved::Cubic(fan_out(
                gpus.iter_mut().collect(),
                |gpu: &mut &mut GpuResources| {
                    OnGpu::carve(d, bases, threshold, gpu, (lease, past), pairs)
                },
            )?);
        }
        let Carved::Cubic(ons) = carved else {
            unreachable!("the scratch holds a pass's tenants")
        };
        let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
        fan_out(work, |(gpu, on)| on.prepare(gpu, coulomb, d.n_aux))?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        let st0 = &state[GPU0];
        let one = OneStore {
            shape,
            pairs: coulomb.len(),
            n_gpus,
        };
        let (bra0, split) = (&ons[GPU0].bra, into.exchange.is_some());
        let Some(p) = self.plan(d, bases.into(), bra0, one, Space::of(st0), split) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no cubic batch of one aux shell fits the ERI buffer; raise it",
            ));
        };

        // Each density and the two factors to the other GPUs through the
        // host, behind the caller's work and the records.
        let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
            .chain([left, right])
            .collect();
        copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

        // The pass, every GPU over its run of the aux batches.
        let hessian_too = into.hessian.is_some();
        let stage = fb_core_gpu::scope!("explicit pass");
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .collect();
        fan_out(work, |((gpu, st), on)| {
            let g = gpu.gpu();
            let run = share(p.batches.len(), g, n_gpus);
            let copies = copies_of(g, st, &p.gl);
            let mine: Vec<Part<'_, f64>> = if copies.is_empty() {
                srcs.clone()
            } else {
                (copies.iter().zip(&srcs))
                    .map(|(copy, src)| part(copy, 0, src.len()))
                    .collect()
            };
            let share = Share {
                run,
                mine: &mine,
                scale,
                slab,
                hessian_too,
            };
            explicit(&p, &share, gpu, st, on)
        })?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        drop(p);

        // The sums over the GPUs in GPU order, on the host, onto gpu0's
        // host ends, which the next pass zeroes on the device first.
        let (on0, ons) = ons.split_first_mut().expect("at least one GPU");
        let (h_t, h_h) = (
            on0.h_t
                .as_mut()
                .expect("the accumulators' host end is home"),
            on0.h_h
                .as_mut()
                .expect("the accumulators' host end is home"),
        );
        for on in ons {
            let (t, h) = (
                on.h_t.as_ref().expect("the accumulators' host end is home"),
                on.h_h.as_ref().expect("the accumulators' host end is home"),
            );
            h_t.iter_mut().zip(t.iter()).for_each(|(s, x)| *s += x);
            h_h.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x);
        }
        let CubicInto {
            three_center,
            exchange,
            hessian,
        } = into;
        three_center.copy_from_slice(&h_t[..tl]);
        if let Some(t_k) = exchange {
            t_k.copy_from_slice(&h_t[tl..2 * tl]);
        }
        if let Some(hessian) = hessian {
            for (k, v) in hessian.iter_mut().enumerate() {
                *v = h_h[k] + h_h[hl + k];
            }
        }
        Ok(())
    }
}

/// One GPU's share of the explicit pass: its `run` of the aux batches,
/// and `mine`, its densities, one a pair, then its left and right factors.
struct Share<'a> {
    run: Range<usize>,
    mine: &'a [Part<'a, f64>],
    scale: f64,
    slab: &'a [f64],
    hessian_too: bool,
}

/// The pass on one GPU, over its share's `run` of the aux batches: the pairs'
/// fitted vectors up from their host end, then [`three_center`] at
/// `ssd3eri3` into `on.t`, and with `hessian_too` at `ssd2eri3` into
/// `on.h`, at `mine`, the GPU's densities, one a pair, then its left and
/// right factors, at `scale`; at the end the
/// accumulators down into their host ends.
fn explicit(
    p: &Plan<'_>,
    share: &Share<'_>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
) -> Status {
    let Share {
        ref run,
        mine,
        scale,
        slab,
        hessian_too,
    } = *share;
    let OnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        dv,
        t,
        h,
        h_dv,
        h_t,
        h_h,
    } = on;
    let q = p.d.n_aux;
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_dv.take().expect("the fitted vectors' host end is home");
        let d_up = (ring.stream()).upload(&mut *dv, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_dv = Some(ring_wait!(d_up)?);
    }
    let records = Records {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
    };
    let (densities, factors) = mine.split_at(mine.len() - 2);
    let coulomb: Vec<_> = (densities.iter().enumerate())
        .map(|(i, &density)| (part(&*dv, q * i, q), density))
        .collect();
    let stores = [Store {
        slab: (None, slab),
        left: factors[0],
        right: factors[1],
        scale,
    }];
    let terms = Terms {
        coulomb: &coulomb,
        stores: &stores,
    };
    let alone = PassGpu {
        gpu,
        st: &mut *st,
        from0: None,
    };
    three_center(p, run.clone(), alone, records, terms, Kernel::Cubic, t)?;
    if hessian_too {
        let alone = PassGpu {
            gpu,
            st: &mut *st,
            from0: None,
        };
        three_center(p, run.clone(), alone, records, terms, Kernel::Hessian, h)?;
    }
    // The accumulators down on the ring stream behind every launch, one
    // wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_t.take().expect("the accumulators' host end is home"), &*t)?
        .join(up.download(h_h.take().expect("the accumulators' host end is home"), &*h)?)?;
    let (t_home, h_home) = ring_wait!(downs)?;
    (*h_t, *h_h) = (Some(t_home), Some(h_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::*;
    use crate::df_eri::ClassDim;

    /// Zn's dimensions in `orbital` with `aux`.
    fn zinc(orbital: &str, aux: &str) -> EriDims {
        let molecule = fb_io::xyz::parse_xyz("1\n\nZn 0 0 0\n", 0, 1).unwrap();
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(fb_io::basis::resolve_basis(orbital).unwrap());
        let aux = place(fb_io::basis::resolve_aux_basis(aux).unwrap());
        EriDims::count(&basis, Some(&aux))
    }

    /// The cubic arm of the derivative kernels' reach (`docs/rules/scf.md`,
    /// "The cubic force constants", E3's three-centre row), within the
    /// Hessian's and equal to it: Zn's g orbital shells in
    /// cc-pVTZ against its l = 8 acCD aux shells, the top of both ladders,
    /// are taken, and the same dimensions with one class an orbital
    /// momentum past g, or one aux shell past l = 8, refused `Unsupported`
    /// naming the cubic's limit, as the Hessian's reach refuses them.
    #[test]
    fn a_basis_past_the_cubic_kernels_is_refused_within_the_hessians_reach() {
        let top = zinc("cc-pvtz", "cc-pvtz-accd-6-6");
        assert!(EriManager::derivatives_reach(&top).is_ok());
        assert!(EriManager::cubic_reach(&top).is_ok());
        let mut orbital = top.clone();
        let l = FB_THREE_CENTER_CUBIC_MAX_MOMENTUM + 1;
        orbital.classes.push(ClassDim {
            la: l,
            lb: l,
            n_pair: 1,
            n_rec: 1,
        });
        // Zn's acCD set reaches l = 8, the top: one shell more, past it.
        let mut aux = top;
        assert_eq!(
            aux.aux_shells_of_l.len(),
            FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM as usize + 1
        );
        aux.aux_shells_of_l.push(1);
        for (dims, past) in [
            (orbital, "orbital shells up to l = 4"),
            (aux, "aux shells up to l = 8"),
        ] {
            assert!(EriManager::derivatives_reach(&dims).is_err());
            let refused = EriManager::cubic_reach(&dims).unwrap_err();
            assert_eq!(refused.kind, ErrorKind::Unsupported);
            assert!(refused.message.contains(past), "{}", refused.message);
        }
    }
}
