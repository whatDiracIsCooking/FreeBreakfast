//! Strongly contracted NEVPT2 of one state, class by class: the port of
//! the first half of `cpp-final:src/nevpt2/energy/energy.cpp`, its README
//! the spec. A state's inputs are [`EnergyInputs`]; one class's norm,
//! energy and amplitudes are [`class_energy`], over the scratch
//! [`scratch`] sizes.
//!
//! # The walk
//!
//! A class builds its RDM-only intermediates once ([`make`]), then walks
//! its batch axis ([`ExtBlock::batch_axis`]) `width` at a time (0 is the
//! whole extent): each step builds its slab ([`slab`]) and contracts it
//! against them into the slab's norm and H tables, one value a perturber,
//! which are read back and finished on the host. The finish is
//! elementwise, so splitting it by slab only reassociates the sums. Srsi
//! fills its whole `(v, v, c)` tables first, since its symmetrization pairs
//! `(r, s)` with `(s, r)` across slabs.
//!
//! **The finish** is PySCF's `_norm_to_energy`: the class's norm `Σ_k N_k`
//! and energy `−Σ_k N_k / (Δ_k + H_k / N_k)` over the perturbers whose
//! norm does not vanish (`|N_k| > 1e-14`), and each perturber's amplitude
//! `c_k = −1 / (Δ_k + H_k / N_k)`, 0 where the guard drops it, so the
//! energy is `Σ_k N_k c_k`. **A one-function class** (the C++ README, "One-function
//! classes"), Srs at two active electrons or Sij at two active holes,
//! keeps every perturber at `c_k = −1 / (Δ_k + η)`, η its one function's
//! Dyall energy `⟨X, Y⟩ / ⟨Y, Y⟩` read from its blocks (X its Dyall
//! block, Y its metric in the pairing its tables contract), none when
//! `⟨Y, Y⟩ ≤ 1e-14`.
//!
//! | class | slab | intermediates | tables | Δ | amplitudes |
//! |---|---|---|---|---|---|
//! | Sijrs | `[i,a,j,b]` | none | none: θ = 2 g_iajb − g_ibja, `Σ g θ` and `Σ g θ / D` | `ε_i + ε_j − ε_a − ε_b` | none |
//! | Sijr | `[r,p,j,i]` | hdm1, a3 | `(r, j, i)`, symmetrized in `(i, j)`, the diagonal halved | `ε_r − ε_j − ε_i` | `(r, j ≤ i)` |
//! | Srsi | `[r,s,i,p]`, `[s,r,i,a]` | k27 | `(r, s, i)` whole, symmetrized in `(r, s)`, the diagonal halved | `ε_r + ε_s − ε_i` | `(r ≤ s, i)` |
//! | Srs | `[r,s,q,p]` | rm2, a7 (over rm3) | `(r, s)` | `ε_r + ε_s` | `(r, s)` |
//! | Sij | `[q,p,i,j]` | hdm2, a9 (over hdm3) | `(i, j)` | `−ε_i − ε_j` | `(i, j)` |
//!
//! Each table is the C++'s einsum strings, by `quadratic` where a slab
//! meets itself through an intermediate. **Sijrs** is `sijrs_kernel`'s
//! fold: the slab permuted to `[j, i, a, b]`, θ by two permutes, its norm
//! a dot, θ divided by `fb_recipes::divide_t1` over the occupied `ε_j` and
//! the "virtual" `ε_a + ε_b − ε_i` of each `(i, a, b)` (the denominator
//! is `ε_j − (ε_a + ε_b − ε_i)`), and its energy a second dot; PySCF
//! applies no guard to it.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `EnergyInputs` | [`EnergyInputs`], row-major, the orbital energies on the host, the identity δ given |
//! | `energy_sijrs`, `sijrs_kernel` | [`class_energy`] of [`Class::Sijrs`]: permute, `divide_t1`, two gemm dots |
//! | `energy_sijr`, `energy_srsi`, `energy_srs`, `energy_sij` at one state | [`class_energy`] of the class |
//! | `norm_to_energy`, `append_sc_amplitudes`, `single_function_*` | the private finish, [`ClassEnergy::amplitudes`] |
//! | `walk_step`, `batch_step`, `slab_buffer` | `width`, the caller's: 0 the whole extent |
//! | `ScAmplitudes`' class lists | [`ClassEnergy::amplitudes`], in the same order |
//!
//! **Not here**: Sr, Si and Sir, the batch from the budget, the footprint
//! and the QD walk over pairs of states.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, ExtBlock, MoBlocks, slab};
use super::intermediates::{Intermediate, make, quadratic, quadratic_scratch};
use crate::OP_N;

/// PySCF's `NUMERICAL_ZERO`: a perturber whose norm is at most this is
/// dropped, and a one-function class whose ⟨Y, Y⟩ is falls back to it.
const NUMERICAL_ZERO: f64 = 1e-14;

/// One state's arrays the classes read, each dense row-major on gpu0 but
/// the orbital energies, which the host finish reads: `n_act` active,
/// `n_core` correlated core and `n_virt` virtual orbitals ([`Counts`]).
/// The energy is a function of `(h, B, c)` through them: B through the
/// slabs, the CI vector through the RDMs. Sr, Si and Sir read the
/// `h1e_v_*`, and those three classes and the RDMs past dm2 the 3-RDMs.
#[derive(Clone, Copy)]
pub struct EnergyInputs<'a> {
    /// The active `h1eff`, `n_act²`.
    pub h1e: Part<'a, f64>,
    /// `h2e[t, u, v, w] = (tv|uw)`, `n_act⁴`, as
    /// [`h2e`](super::integrals::h2e) writes it.
    pub h2e: Part<'a, f64>,
    /// `h1eff[v, a] − Σ_b (vb|ba)`, `n_virt × n_act`: Sr's.
    pub h1e_v_sr: Part<'a, f64>,
    /// `h1eff[a, c]`, `n_act × n_core`: Si's.
    pub h1e_v_si: Part<'a, f64>,
    /// `h1eff[v, c]`, `n_virt × n_core`: Sir's.
    pub h1e_v_sir: Part<'a, f64>,
    /// The spin-summed 1-RDM, `n_act²`.
    pub dm1: Part<'a, f64>,
    /// The 2-RDM, `n_act⁴`, PySCF `make_dm123`'s.
    pub dm2: Part<'a, f64>,
    /// The 3-RDM, `n_act⁶`, `make_dm123`'s, not reordered.
    pub dm3: Part<'a, f64>,
    /// PySCF's f3ca, `n_act⁶`.
    pub f3ca: Part<'a, f64>,
    /// PySCF's f3ac, `n_act⁶`.
    pub f3ac: Part<'a, f64>,
    /// The identity, `n_act²`: the intermediates' δ.
    pub delta: Part<'a, f64>,
    /// The canonical correlated core orbital energies, `n_core`, host.
    pub e_core: &'a [f64],
    /// The canonical virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a [f64],
}

/// A strongly contracted class, PySCF's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// S(0), two core to two virtual: no RDM.
    Sijrs,
    /// S(+1), two core and an active to a virtual.
    Sijr,
    /// S(−1), a core to two virtual and an active.
    Srsi,
    /// S(−2), two active to two virtual.
    Srs,
    /// S(+2), two core to two active.
    Sij,
}

/// One class's answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// `Σ_k N_k`.
    pub norm: f64,
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// `c_k` per perturber, the module's table's order: the state's
    /// first-order wave function holds `c_k P_k V|Ψ⟩`. Empty for Sijrs.
    pub amplitudes: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    fn none() -> ClassEnergy {
        ClassEnergy {
            norm: 0.0,
            energy: 0.0,
            amplitudes: Vec::new(),
        }
    }
}

/// A class's walk: its step and its scratch.
struct Plan {
    /// The batch's width, at most the extent.
    step: usize,
    /// Doubles on gpu0 and pinned.
    device: usize,
    pinned: usize,
}

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `width` (0 the whole extent): the class's
/// intermediates, then the larger of their builds' scratch and the walk's
/// (its slabs, tables and contractions); pinned, its tables and what the
/// one-function test reads.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Class, scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Srs, &counts, 0).unwrap();
/// let (one, _) = scratch(Class::Srs, &counts, 1).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(class: Class, counts: &Counts, width: usize) -> Result<(usize, usize)> {
    plan(class, counts, width).map(|p| (p.device, p.pinned))
}

/// Whether the class has a perturber over these counts.
fn walked(class: Class, c: &Counts) -> bool {
    match class {
        Class::Sijrs | Class::Sijr | Class::Srsi => c.core > 0 && c.virt > 0,
        Class::Srs => c.virt > 0,
        Class::Sij => c.core > 0,
    }
}

/// The slab block, and its walk's slabs, of a class.
fn slabs(class: Class) -> &'static [ExtBlock] {
    match class {
        Class::Sijrs => &[ExtBlock::Sijrs],
        Class::Sijr => &[ExtBlock::Sijr],
        Class::Srsi => &[ExtBlock::Srsi, ExtBlock::SrsiT],
        Class::Srs => &[ExtBlock::Srs],
        Class::Sij => &[ExtBlock::Sij],
    }
}

/// A slab's extents over a batch of `nb`.
fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// A table's terms: the C++'s string and scale, and whether its Y is
/// the class's second slab (Srsi's `h_b`) rather than its first.
type Terms = &'static [(&'static str, f64, bool)];

/// The norm table's terms, over the norm's M.
fn table_terms(class: Class) -> Terms {
    match class {
        Class::Sijr => &[
            ("rpji,raji,pa->rji", 2.0, false),
            ("rpji,raij,pa->rji", -1.0, false),
        ],
        Class::Srsi => &[
            ("rsip,rsia,pa->rsi", 2.0, false),
            ("rsip,sria,pa->rsi", -1.0, true),
        ],
        Class::Srs => &[("rsqp,rsba,pqba->rs", 0.5, false)],
        Class::Sij => &[("qpij,baij,pqab->ij", 0.5, false)],
        Class::Sijrs => &[],
    }
}

/// H's terms, over H's M: the norm's strings, but Srs's, which reads a7
/// `pqab` where the norm reads rm2 `pqba`.
fn h_terms(class: Class) -> Terms {
    match class {
        Class::Srs => &[("rsqp,rsba,pqab->rs", 0.5, false)],
        _ => table_terms(class),
    }
}

/// The intermediates a class's walk reads: the norm's M (none for Srsi,
/// whose is dm1) and H's.
fn kept(class: Class) -> (Option<Intermediate>, Intermediate) {
    match class {
        Class::Sijr => (Some(Intermediate::Hdm1), Intermediate::A3),
        Class::Srsi => (None, Intermediate::K27),
        Class::Srs => (Some(Intermediate::Rm2), Intermediate::A7),
        _ => (Some(Intermediate::Hdm2), Intermediate::A9),
    }
}

fn plan(class: Class, counts: &Counts, width: usize) -> Result<Plan> {
    let (n, nc, nv) = (counts.act, counts.core, counts.virt);
    let first = slabs(class)[0];
    let extent = first.shape(counts)[first.batch_axis()];
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(class, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let slab_len = |b: ExtBlock| slab_dims(b, counts, step).iter().product::<usize>();
    if class == Class::Sijrs {
        let len = slab_len(ExtBlock::Sijrs);
        return Ok(Plan {
            step,
            device: 2 * len + nc * nv * nv + nc + 2,
            pinned: (nc * nv * nv).max(2),
        });
    }
    // The tables: whole for Srsi, a step's for the others.
    let count = match class {
        Class::Sijr => step * nc * nc,
        Class::Srsi => nv * nv * nc,
        Class::Srs => step * nv,
        _ => step * nc,
    };
    let mk = |i: Intermediate| i.scratch(n);
    let (n4, n6) = (n.pow(4), n.pow(6));
    let (kept_len, build) = match class {
        Class::Sijr => (
            2 * n * n,
            mk(Intermediate::Hdm1)?.max(mk(Intermediate::A3)?),
        ),
        Class::Srsi => (n * n + 2 * count, mk(Intermediate::K27)?),
        Class::Srs => (
            2 * n4,
            mk(Intermediate::Rm2)?.max(n6 + mk(Intermediate::Rm3)?.max(mk(Intermediate::A7)?)),
        ),
        _ => (
            2 * n4,
            (n4 + mk(Intermediate::Dm2b)?.max(mk(Intermediate::Hdm2)?))
                .max(n6 + mk(Intermediate::Hdm3)?.max(mk(Intermediate::A9)?)),
        ),
    };
    let all = [n; 4];
    let m_dims = &all[..kept(class).1.rank()];
    let mut work = 0;
    for &b in slabs(class) {
        work = work.max(b.scratch(counts, step));
    }
    let x = slab_dims(slabs(class)[0], counts, step);
    let y = slab_dims(*slabs(class).last().unwrap_or(&first), counts, step);
    for &(spec, _, second) in table_terms(class).iter().chain(h_terms(class)) {
        let y = if second { &y } else { &x };
        work = work.max(quadratic_scratch(spec, [&x, y, m_dims])?);
    }
    let slabs_len: usize = slabs(class).iter().map(|&b| slab_len(b)).sum();
    let tables = if class == Class::Srsi { 0 } else { 2 * count };
    let walk = slabs_len + tables + work;
    // Srs and Sij read dm1 and η's two dots back, and permute Srs's Y
    // beside them.
    let (pinned, eta) = match class {
        Class::Srs | Class::Sij => ((2 * count).max(n * n).max(2), n4 + 2),
        _ => (2 * count, 0),
    };
    Ok(Plan {
        step,
        device: kept_len + build.max(walk).max(eta),
        pinned,
    })
}

/// `class`'s norm, energy and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, its slabs `width` of its batch axis at a
/// time (0 the whole extent), each read back through the host end `host`
/// (the module's "The walk"). `scratch` and `host` hold [`scratch`]'s
/// doubles. It synchronizes once a slab.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; an intermediate's, a slab's, a contraction's, a copy's or a
/// divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    !matches!(class, Class::Srs | Class::Sij) || inputs.dm3.len() == counts.act.pow(6),
    "Srs's and Sij's dm3 is n_act⁶"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the blocks, the state and the two tenants"
)]
#[track_caller]
pub fn class_energy<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    width: usize,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let plan = plan(class, counts, width)?;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
    };
    if class == Class::Sijrs {
        return walk.sijrs(blocks, plan.step, scratch);
    }
    walk.class(class, blocks, plan.step, scratch)
}

/// What every step of a walk reads.
struct Walk<'w, 'a, H> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    inputs: &'w EnergyInputs<'a>,
    host: &'w mut Option<H>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Walk<'_, '_, H> {
    /// `f` of `src` read back through the host end.
    #[track_caller]
    fn read<R>(&mut self, src: &impl DeviceSlice<f64>, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let end = crate::home(self.host, "nevpt2 SC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = crate::home(self.host, "nevpt2 SC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// Sijrs: per slab, `g` permuted to `[j, i, a, b]`, θ, its norm, θ
    /// over D, its energy (the module's table).
    #[track_caller]
    fn sijrs(
        &mut self,
        blocks: &MoBlocks<impl DeviceSlice<f64>>,
        step: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let (nc, nv) = (self.counts.core, self.counts.virt);
        let len = step * nv * nc * nv;
        let (mut slab_buf, mut rest) = split_at_mut(scratch, len);
        let (mut gp, mut rest) = split_at_mut(&mut rest, len);
        let (mut w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
        let (mut eps, mut acc) = split_at_mut(&mut rest, nc);
        // The "virtual" energy of each (i, a, b): ε_a + ε_b − ε_i.
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        let values = e_core.iter().flat_map(|&ei| {
            e_virt
                .iter()
                .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
        });
        self.put(&mut w, values)?;
        self.put(&mut eps, e_core.iter().copied())?;
        gpu.stream().zero(&mut part_mut(&mut acc, 0, 2))?;
        let mut b0 = 0;
        while b0 < nc {
            let b1 = (b0 + step).min(nc);
            let nb = b1 - b0;
            let len = nb * nv * nc * nv;
            let k = i32::try_from(len).map_err(|_| {
                Error::config(format!(
                    "nevpt2 Sijrs: a slab of {len} is past the BLAS's 32-bit dispatch"
                ))
            })?;
            let mut g = part_mut(&mut slab_buf, 0, len);
            slab(
                gpu,
                self.counts,
                blocks,
                ExtBlock::Sijrs,
                b0..b1,
                &mut g,
                &mut part_mut(&mut gp, 0, 0),
            )?;
            // gp[j, i, a, b] = g[i, a, j, b]; θ = 2 gp − gp[j, i, b, a],
            // into the slab's buffer.
            let laid = Block::whole(&[nc, nb, nv, nv]);
            let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
            let mut gpl = part_mut(&mut gp, 0, len);
            permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
            let gpr = part(&gpl, 0, len);
            permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
            let swapped = laid.permuted(&[0, 1, 3, 2]);
            permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
            // Σ g θ, then θ / D, then Σ g θ / D, each a 1 × 1 gemm.
            let mut norm = part_mut(&mut acc, 0, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
            let eps_vir = part(&w, b0 * nv * nv, nb * nv * nv);
            divide_t1(gpu, &part(&eps, 0, nc), &eps_vir, &mut g)?;
            let mut energy = part_mut(&mut acc, 1, 1);
            gpu.gemm(
                OP_N,
                OP_N,
                1,
                1,
                k,
                1.0,
                &gpr,
                1,
                &g,
                k,
                1.0,
                &mut energy,
                1,
            )?;
            b0 = b1;
        }
        let sums = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }

    /// Sijr, Srsi, Srs or Sij: its intermediates, then its walk.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &MoBlocks<impl DeviceSlice<f64>>,
        step: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let (n, nc, nv) = (self.counts.act, self.counts.core, self.counts.virt);
        let inputs = *self.inputs;
        let (norm_m, h_m) = kept(class);
        let lm = norm_m.map_or(0, |m| m.len(n));
        let lh = h_m.len(n);
        let (mut m_norm, mut rest) = split_at_mut(scratch, lm);
        let (mut m_h, mut rest) = split_at_mut(&mut rest, lh);
        // Srsi's tables are whole, beside its walk.
        let whole = if class == Class::Srsi {
            nv * nv * nc
        } else {
            0
        };
        let (mut tables_whole, mut region) = split_at_mut(&mut rest, 2 * whole);

        // The intermediates.
        let (n4, n6) = (n.pow(4), n.pow(6));
        match class {
            Class::Sijr => {
                make(
                    gpu,
                    Intermediate::Hdm1,
                    n,
                    &inputs,
                    &[],
                    &mut m_norm,
                    &mut region,
                )?;
                let hdm1 = [(Intermediate::Hdm1, part(&m_norm, 0, lm))];
                make(
                    gpu,
                    Intermediate::A3,
                    n,
                    &inputs,
                    &hdm1,
                    &mut m_h,
                    &mut region,
                )?;
            }
            Class::Srsi => {
                make(
                    gpu,
                    Intermediate::K27,
                    n,
                    &inputs,
                    &[],
                    &mut m_h,
                    &mut region,
                )?;
            }
            Class::Srs => {
                make(
                    gpu,
                    Intermediate::Rm2,
                    n,
                    &inputs,
                    &[],
                    &mut m_norm,
                    &mut region,
                )?;
                let (rm3, mut work) = split_at_mut(&mut region, n6);
                let mut rm3 = rm3;
                let rm2 = (Intermediate::Rm2, part(&m_norm, 0, lm));
                make(
                    gpu,
                    Intermediate::Rm3,
                    n,
                    &inputs,
                    &[rm2],
                    &mut rm3,
                    &mut work,
                )?;
                let built = [rm2, (Intermediate::Rm3, part(&rm3, 0, n6))];
                make(
                    gpu,
                    Intermediate::A7,
                    n,
                    &inputs,
                    &built,
                    &mut m_h,
                    &mut work,
                )?;
            }
            _ => {
                {
                    let (mut dm2b, mut work) = split_at_mut(&mut region, n4);
                    make(
                        gpu,
                        Intermediate::Dm2b,
                        n,
                        &inputs,
                        &[],
                        &mut dm2b,
                        &mut work,
                    )?;
                    let built = [(Intermediate::Dm2b, part(&dm2b, 0, n4))];
                    make(
                        gpu,
                        Intermediate::Hdm2,
                        n,
                        &inputs,
                        &built,
                        &mut m_norm,
                        &mut work,
                    )?;
                }
                let (mut hdm3, mut work) = split_at_mut(&mut region, n6);
                let hdm2 = (Intermediate::Hdm2, part(&m_norm, 0, lm));
                make(
                    gpu,
                    Intermediate::Hdm3,
                    n,
                    &inputs,
                    &[hdm2],
                    &mut hdm3,
                    &mut work,
                )?;
                let built = [hdm2, (Intermediate::Hdm3, part(&hdm3, 0, n6))];
                make(
                    gpu,
                    Intermediate::A9,
                    n,
                    &inputs,
                    &built,
                    &mut m_h,
                    &mut work,
                )?;
            }
        }
        // Srsi's norm reads dm1 itself.
        let m_norm = if class == Class::Srsi {
            inputs.dm1
        } else {
            part(&m_norm, 0, lm)
        };
        let m_h = part(&m_h, 0, lh);
        let eta = self.eta(class, m_norm, m_h, &mut region)?;
        if class == Class::Srsi {
            gpu.stream().zero(&mut tables_whole)?;
        }

        let all = [n; 4];
        let m_dims = &all[..h_m.rank()];
        let first = slabs(class)[0];
        let last = slabs(class)[slabs(class).len() - 1];
        let extent = first.shape(self.counts)[first.batch_axis()];
        let mut sums = (0.0, 0.0);
        let mut amplitudes = Vec::new();
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let xd = slab_dims(first, self.counts, nb);
            let yd = slab_dims(last, self.counts, nb);
            let (xl, yl): (usize, usize) = (xd.iter().product(), yd.iter().product());
            let two = first != last;
            let (mut x, mut rest) = split_at_mut(&mut region, xl);
            let (mut y, mut rest) = split_at_mut(&mut rest, if two { yl } else { 0 });
            let count = match class {
                Class::Sijr => nb * nc * nc,
                Class::Srsi => 0,
                Class::Srs => nb * nv,
                _ => nb * nc,
            };
            let (mut tables_step, mut work) = split_at_mut(&mut rest, 2 * count);
            slab(gpu, self.counts, blocks, first, b0..b1, &mut x, &mut work)?;
            if two {
                slab(gpu, self.counts, blocks, last, b0..b1, &mut y, &mut work)?;
            }
            let xs = (part(&x, 0, xl), xd.as_slice());
            let ys = if two {
                (part(&y, 0, yl), yd.as_slice())
            } else {
                xs
            };
            // This step's norm and H tables: Srsi's rows of its whole ones.
            let srsi = class == Class::Srsi;
            let (norm_at, h_at) = if srsi {
                (b0 * nv * nc, whole + b0 * nv * nc)
            } else {
                gpu.stream().zero(&mut tables_step)?;
                (0, count)
            };
            let mut tab = if srsi {
                part_mut(&mut tables_whole, 0, 2 * whole)
            } else {
                part_mut(&mut tables_step, 0, 2 * count)
            };
            let (_, mut from) = split_at_mut(&mut tab, norm_at);
            // Each target is written within its table's first rows.
            let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
            for (terms, m, table) in [
                (table_terms(class), m_norm, &mut t_norm),
                (h_terms(class), m_h, &mut t_h),
            ] {
                for &(spec, alpha, second) in terms {
                    let y = if second { ys } else { xs };
                    quadratic(gpu, spec, xs, y, (m, m_dims), alpha, table, &mut work)?;
                }
            }
            if !srsi {
                let (counts, inputs) = (self.counts, self.inputs);
                self.read(&part(&tables_step, 0, 2 * count), |t| {
                    let tables = t.split_at(count);
                    let at = (b0, b1);
                    finish(
                        counts,
                        inputs,
                        class,
                        at,
                        tables,
                        eta,
                        &mut sums,
                        &mut amplitudes,
                    );
                })?;
            }
            b0 = b1;
        }
        if class == Class::Srsi {
            let (counts, inputs) = (self.counts, self.inputs);
            self.read(&part(&tables_whole, 0, 2 * whole), |t| {
                let tables = t.split_at(whole);
                finish(
                    counts,
                    inputs,
                    class,
                    (0, nv),
                    tables,
                    eta,
                    &mut sums,
                    &mut amplitudes,
                );
            })?;
        }
        Ok(ClassEnergy {
            norm: sums.0,
            energy: sums.1,
            amplitudes,
        })
    }

    /// A one-function class's η, or none (the module's "The walk"): Srs at
    /// two active electrons, X a7 and Y rm2 read `pqba`; Sij at two active
    /// holes, X a9 and Y hdm2. The electrons are tr dm1, rounded; ⟨X, Y⟩
    /// and ⟨Y, Y⟩ two gemm dots into `scratch`, Srs's Y permuted there
    /// first.
    #[track_caller]
    fn eta(
        &mut self,
        class: Class,
        m_norm: Part<'_, f64>,
        m_h: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<f64>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        if !matches!(class, Class::Srs | Class::Sij) {
            return Ok(None);
        }
        let dm1 = self.inputs.dm1;
        let electrons = self.read(&dm1, |d| (0..n).map(|p| d[p * n + p]).sum::<f64>())?;
        let holes = 2.0 * n as f64 - electrons;
        let one = if class == Class::Srs {
            electrons
        } else {
            holes
        };
        if one.round() != 2.0 {
            return Ok(None);
        }
        let n4 = n.pow(4);
        let k = i32::try_from(n4).map_err(|_| {
            Error::config(format!(
                "nevpt2 {class:?}: n_act⁴ is past the BLAS's 32-bit dispatch"
            ))
        })?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&m_norm, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            m_norm
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        for (at, x) in [(0, m_h), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let [xy, yy] = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok((yy > NUMERICAL_ZERO).then(|| xy / yy))
    }
}

/// One read's share of a class: its tables packed into perturbers
/// (Sijr's over `(r, j ≤ i)`, Srsi's over `(r ≤ s, i)`, each the sum of a
/// pair, the diagonal halved), each one's Δ over the batch `[b0, b1)`, and
/// PySCF's `_norm_to_energy` summed into `sums`, each amplitude appended.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
fn finish(
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    class: Class,
    (b0, b1): (usize, usize),
    (norm, h): (&[f64], &[f64]),
    eta: Option<f64>,
    sums: &mut (f64, f64),
    amplitudes: &mut Vec<f64>,
) {
    let (nc, nv) = (counts.core, counts.virt);
    let (ec, ev) = (inputs.e_core, inputs.e_virt);
    let mut add = |a: usize, b: usize, scale: f64, d: f64| {
        let (n_k, h_k) = (scale * (norm[a] + norm[b]), scale * (h[a] + h[b]));
        let c = match eta {
            Some(eta) => -1.0 / (d + eta),
            None if n_k.abs() > NUMERICAL_ZERO => -1.0 / (d + h_k / n_k),
            None => 0.0,
        };
        sums.0 += n_k;
        sums.1 += n_k * c;
        amplitudes.push(c);
    };
    let half = |same: bool| if same { 0.5 } else { 1.0 };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate().skip(j) {
                        add(at(r, j, i), at(r, i, j), half(i == j), e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
            for (r, &e_r) in ev.iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate().skip(r) {
                    for (i, &e_i) in ec.iter().enumerate() {
                        add(at(r, s, i), at(s, r, i), half(r == s), e_r + e_s - e_i);
                    }
                }
            }
        }
        // One perturber an element: the pair is the element twice.
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    let k = r * nv + s;
                    add(k, k, 0.5, e_r + e_s);
                }
            }
        }
        _ => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    let k = i * nc + j;
                    add(k, k, 0.5, -(e_i + e_j));
                }
            }
        }
    }
}
