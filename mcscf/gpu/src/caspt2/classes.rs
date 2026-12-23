//! The classes whose blocks need at most the 3-RDM, Sijrs, Sijr, Srsi, Srs
//! and Sij (`docs/caspt2.md`, "The classes"): each one's metric S and Fock
//! block A ([`class_block`]), and its uncoupled energy and amplitudes
//! ([`class_energy`]), over a state's [`Inputs`].
//!
//! **S, b and the walk are PC-NEVPT2's** (`nevpt2::pc`, "The solve"): the
//! metric's intermediates by `nevpt2::intermediates::make`, its regrouping,
//! cut and eigenbasis by PC's solve, and the right-hand side walked over
//! the external slabs a batch at a time into `y_t = Tᵀ x_t` and finished
//! by PC's finish, so a class's basis, its tuples' order and its weights
//! (Sijr's and Srsi's `2 direct − exchange`, Srs's and Sij's ½) are PC's.
//! Only K changes: the solve reads A in its place. The oracle's metric at
//! a tuple of distinct external indices, its direct block, is 2 S for
//! Sijr and Srsi and S for Srs and Sij; the exchange block is −½ of the
//! direct one in each, so the ± blocks are multiples of one S and one
//! solve serves both, which is what PC's weights sum.
//!
//! **A** (`docs/caspt2.md`, "The classes") is S's RDM expression with
//! each `⟨X⟩` replaced by `⟨X F⟩` and each constant by E0^act, less
//! E0^act S, plus the label dressing. The expression is linear in its
//! constant and its RDMs, so the first two terms are one evaluation of it
//! at the constant 0 over the connected RDMs
//!
//! ```text
//! d1′ = dm2f − E0^act dm1,   d2′ = dm3f − E0^act dm2
//! ```
//!
//! which is `make_transition` of S's intermediates at overlap 0 (its rows
//! of δ alone scaled by the overlap), d1′ and d2′ in place of dm1 and dm2.
//! The dressing `Σ_λ s_λ Σ_w f_{q_λ w} S_{P, Q[q_λ → w]}` acts on Ω_Q's
//! active labels, S's column indices: created into (+1) by Sijr's one
//! and Sij's two, annihilated from (−1) by Srsi's one and Srs's two. Each
//! is one gemm over S against f_tu, its first label of two a strided
//! batch. A is left unsymmetrized; the solve symmetrizes it. Sijrs has no
//! active label: S is 1 a function, A is 0, and its energy is SC's over
//! the canonical orbital energies.
//!
//! **The denominators** are `λ_k + Δ_t`, λ A's eigenvalues over S's kept
//! range and Δ_t the tuple's virtual less its core orbital energies, the
//! canonical ones of [`Inputs::canonical`]. The cut is PC's,
//! `max(1e-13, 100 ε √d)` of S's largest eigenvalue, no further floor.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::{FockBlock, Inputs};
use crate::nevpt2::integrals::{Counts, slab};
use crate::nevpt2::intermediates::{Intermediate, make, make_transition};
use crate::nevpt2::pc::{self, ClassEnergy, Poles, Walk, finish_over};
use crate::nevpt2::sc::{self, Batch, Class, EnergyInputs};
use crate::{OP_N, OP_T};

/// The metric's intermediates of a class, each after those it reads: the
/// last is S itself, or (Srs's) S's regrouping source; Srsi's S is dm1.
fn metric(class: Class) -> &'static [Intermediate] {
    match class {
        Class::Sijr => &[Intermediate::Hdm1],
        Class::Srs => &[Intermediate::Rm2],
        Class::Sij => &[Intermediate::Dm2b, Intermediate::Hdm2],
        _ => &[],
    }
}

/// The intermediate PC's solve reads as K, which here is A.
fn dyall(class: Class) -> Intermediate {
    match class {
        Class::Sijr => Intermediate::A3,
        Class::Srsi => Intermediate::K27,
        Class::Srs => Intermediate::A7,
        _ => Intermediate::A9,
    }
}

/// The signs of Ω_Q's active labels, `+1` created into, `−1` annihilated
/// from, in S's column order.
fn labels(class: Class) -> &'static [f64] {
    match class {
        Class::Sijr => &[1.0],
        Class::Srsi => &[-1.0],
        Class::Srs => &[-1.0, -1.0],
        Class::Sij => &[1.0, 1.0],
        _ => &[],
    }
}

/// Whether A reads d2′, dm3f less E0^act dm2.
fn reads_dm3(class: Class) -> bool {
    matches!(class, Class::Srs | Class::Sij)
}

/// `class` is one of this module's five.
///
/// # Errors
/// `InvalidConfig` naming Sr, Si or Sir, whose A reads dm4f.
fn built(class: Class) -> Result<()> {
    match class {
        Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij => Ok(()),
        _ => Err(Error::config(format!(
            "caspt2 {class:?}: its Fock block reads dm4f, which this module does not take"
        ))),
    }
}

/// The front of a class's scratch: the zeros every field of its
/// `EnergyInputs` that nothing here reads points at
/// (`max(n_act⁴, n_virt n_act, n_act n_core, n_virt n_core)`), δ, f_tu
/// and d1′ (`n_act²` each), and d2′ (`n_act⁴`, Srs's and Sij's).
fn front_len(class: Class, c: &Counts) -> usize {
    let n = c.act;
    zeros_len(c) + 3 * n * n + usize::from(reads_dm3(class)) * n.pow(4)
}

/// The zeros of [`front_len`].
fn zeros_len(c: &Counts) -> usize {
    (c.act.pow(4))
        .max(c.virt * c.act)
        .max(c.act * c.core)
        .max(c.virt * c.core)
}

/// The metric's intermediates' doubles.
fn made_len(class: Class, n: usize) -> usize {
    metric(class).iter().map(|m| m.len(n)).sum()
}

/// The doubles building S and A takes past the made intermediates: the
/// intermediates once more over d1′ and d2′, and the most any one's
/// build takes.
fn build_len(class: Class, n: usize) -> Result<usize> {
    let most = metric(class)
        .iter()
        .try_fold(0, |most, m| Ok::<_, Error>(most.max(m.scratch(n)?)))?;
    Ok(made_len(class, n) + most)
}

/// The device doubles of scratch [`class_block`] takes for `class` over
/// `counts`: 0 for Sijrs, which has no block, and for a class with no
/// active orbital.
///
/// ```
/// use fb_mcscf::caspt2::classes::block_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// assert_eq!(block_scratch(Class::Sijrs, &counts).unwrap(), 0);
/// assert!(block_scratch(Class::Sij, &counts).unwrap() > block_scratch(Class::Sijr, &counts).unwrap());
/// ```
///
/// # Errors
/// `InvalidConfig` for Sr, Si or Sir, whose A reads dm4f; an
/// intermediate's refusal of its size.
pub fn block_scratch(class: Class, counts: &Counts) -> Result<usize> {
    built(class)?;
    let n = counts.act;
    if class == Class::Sijrs || n == 0 {
        return Ok(0);
    }
    Ok(front_len(class, counts) + made_len(class, n) + build_len(class, n)?)
}

/// A class's walk at a batch: its step and its scratch.
struct Plan {
    step: usize,
    device: usize,
    pinned: usize,
}

/// Whether `class` has no perturber over `c`, or (Sijrs) none but its
/// own.
fn empty(class: Class, c: &Counts) -> bool {
    let (d, extent) = pc::sizes(class, c);
    class != Class::Sijrs && (d == 0 || pc::tuples(class, c, extent) == 0)
}

/// `class`'s walk over `c` at a batch of `width` (0 the whole extent),
/// `lwork` syevd's work at every order up to its basis.
fn plan(class: Class, c: &Counts, width: usize, lwork: usize) -> Result<Plan> {
    let n = c.act;
    let (d, extent) = pc::sizes(class, c);
    let front = front_len(class, c);
    if class == Class::Sijrs {
        let (device, pinned) = sc::scratch(class, c, Batch::Width(width))?;
        return Ok(Plan {
            step: width,
            device: front + device,
            pinned: pinned.max(n * n),
        });
    }
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if empty(class, c) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let solve = 7 * d * d + 3 * d + lwork.max(pc::regroup_scratch(class, n)?);
    let y = pc::shares(class) * pc::tuples(class, c, step) * d;
    let out = Block::whole(&pc::y_dims(class, c, step, d));
    let t = Block::whole(&pc::t_dims(class, n, d));
    let (mut slabs, mut most) = (0, 0);
    for &(block, spec, _, _) in pc::walked(class) {
        let dims = pc::slab_dims(block, c, step);
        slabs += dims.iter().product::<usize>();
        let bytes = contract_bytes(spec, &Block::whole(&dims), &t, &out)?;
        most = most
            .max(block.scratch(c, step))
            .max(bytes.div_ceil(size_of::<f64>()));
    }
    let region = build_len(class, n)?.max(solve).max(y + slabs + most);
    Ok(Plan {
        step,
        device: front + made_len(class, n) + 3 * d * d + region,
        pinned: (d * d).max(y).max(n * n),
    })
}

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `batch` ([`Batch::Budget`]'s least, a batch
/// of one), `lwork` syevd's work at every order up to the class's basis
/// (`n_act` for Sijr and Srsi, `n_act²` for Srs and Sij):
/// `fb_core_gpu::device::syevd_lwork(1..=d, …)`. On gpu0: the front (the
/// zeros, δ, f_tu, d1′, d2′), the metric's intermediates, S, A and T,
/// then the largest of their build, PC's solve and the walk (its `y`, its
/// slabs and their contraction); pinned, U, `y` or δ. Sijrs's is the
/// front and `sc::scratch`'s. Beside them [`class_energy`] takes one
/// `i32` on gpu0 and one pinned, the eigensolves' flag.
///
/// ```
/// use fb_mcscf::caspt2::classes::class_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = class_scratch(Class::Srs, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = class_scratch(Class::Srs, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(class_scratch(Class::Srs, &counts, Batch::Budget, 64).unwrap().0, one);
/// ```
///
/// # Errors
/// `InvalidConfig` for Sr, Si or Sir, whose A reads dm4f, or for a
/// contraction past the BLAS's 32-bit dispatch.
pub fn class_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    built(class)?;
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork).map(|p| (p.device, p.pinned))
}

/// The plan of `class`'s walk at `batch` over `room`, `(device, pinned)`
/// doubles: [`Batch::Budget`] the widest that fits.
///
/// # Errors
/// `InvalidConfig` naming the class when the plan does not fit `room`.
fn fit(class: Class, c: &Counts, batch: Batch, lwork: usize, room: (usize, usize)) -> Result<Plan> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let extent = pc::sizes(class, c).1;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |d: usize| d.saturating_mul(size_of::<f64>());
            let room = (bytes(room.0) as u64, bytes(room.1) as u64);
            widest(&widths, room, |w| {
                plan(class, c, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan(class, c, width, lwork)?;
    if room.0 < plan.device || room.1 < plan.pinned {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            room.0, room.1, plan.device, plan.pinned
        )));
    }
    Ok(plan)
}

/// The front of `scratch` ([`front_len`]) filled for the state `inputs`:
/// the zeros, δ up through `host` (at least `n_act²` doubles), f_tu out
/// of the state's f, and d1′ and d2′ (the module's "A"), E0^act the
/// state's.
#[track_caller]
fn fill_front<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    host: &mut Option<H>,
    front: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let c = inputs.space.counts;
    let n = c.act;
    let on = gpu.stream();
    let (mut zeros, mut rest) = split_at_mut(front, zeros_len(&c));
    let (mut delta, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut f_act, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut d1, mut d2) = split_at_mut(&mut rest, n * n);
    on.zero(&mut zeros)?;
    let mut end = crate::home(host, "caspt2's");
    for (k, to) in end[..n * n].iter_mut().enumerate() {
        *to = f64::from(u8::from(k % (n + 1) == 0));
    }
    *host = Some(turn_read!(on.upload(&mut delta, end)?)?);
    if n == 0 {
        return Ok(());
    }
    let e0_act = inputs.e0 - 2.0 * inputs.canonical.e_core.iter().sum::<f64>();
    let block = inputs.space.block(FockBlock::Active);
    permute(
        gpu,
        1.0,
        (&inputs.fock, &block),
        0.0,
        (&mut f_act, &Block::whole(&[n, n])),
    )?;
    // d1′ = dm2 f − E0^act dm1 and d2′ = dm3 f − E0^act dm2, each a gemv
    // over f_tu: row-major dm[·, wx] is the column-major n_act² × · it
    // reads transposed. In range: n_act⁴ is within a basis of n_act² the
    // solve dispatches.
    let (n2, n4) = ((n * n) as i32, n.pow(4) as i32);
    on.copy_device(&mut d1, &inputs.dm1)?;
    gpu.gemv(OP_T, n2, n2, 1.0, &inputs.dm2, n2, &f_act, -e0_act, &mut d1)?;
    if reads_dm3(class) {
        on.copy_device(&mut d2, &inputs.dm2)?;
        gpu.gemv(OP_T, n2, n4, 1.0, &inputs.dm3, n2, &f_act, -e0_act, &mut d2)?;
    }
    Ok(())
}

/// The state's arrays as SC's and PC's functions take them, out of a
/// filled `front` ([`fill_front`]), and what S and A are built from: dm1,
/// dm2 and dm3 the state's, δ the identity, the correlated core's and the
/// virtuals' canonical energies, and every field nothing here reads the
/// front's zeros.
fn read_front<'f>(
    class: Class,
    inputs: &Inputs<'f>,
    front: &'f impl DeviceSlice<f64>,
) -> (EnergyInputs<'f>, Connected<'f>) {
    let c = inputs.space.counts;
    let n = c.act;
    let z = zeros_len(&c);
    let zeros = |len: usize| part(front, 0, len);
    let of = EnergyInputs {
        h1e: zeros(n * n),
        h2e: zeros(n.pow(4)),
        h1e_v_sr: zeros(c.virt * n),
        h1e_v_si: zeros(n * c.core),
        h1e_v_sir: zeros(c.virt * c.core),
        dm1: inputs.dm1,
        dm2: inputs.dm2,
        dm3: inputs.dm3,
        f3ca: zeros(0),
        f3ac: zeros(0),
        delta: part(front, z, n * n),
        e_core: &inputs.canonical.e_core[inputs.space.frozen..],
        e_virt: &inputs.canonical.e_virt,
    };
    let connected = Connected {
        f_act: part(front, z + n * n, n * n),
        d1: part(front, z + 2 * n * n, n * n),
        d2: part(
            front,
            z + 3 * n * n,
            usize::from(reads_dm3(class)) * n.pow(4),
        ),
    };
    (of, connected)
}

/// The intermediates `list` of `of` into the head of `out`, each after
/// those it reads: [`make`]'s, or with `connected` [`make_transition`]'s
/// at overlap 0 over d1′ and d2′; `work` their builds' scratch.
#[track_caller]
fn make_list(
    gpu: &GpuResources,
    list: &[Intermediate],
    n: usize,
    (of, connected): (&EnergyInputs<'_>, bool),
    out: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let mut at = 0;
    for (k, &which) in list.iter().enumerate() {
        let (done, mut tail) = split_at_mut(out, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = list[..k]
            .iter()
            .scan(0, |o, &m| {
                *o += m.len(n);
                Some((m, part(&done, *o - m.len(n), m.len(n))))
            })
            .collect();
        let mut into = part_mut(&mut tail, 0, which.len(n));
        if connected {
            make_transition(gpu, which, n, (of, 0.0), &earlier, &mut into, work)?;
        } else {
            make(gpu, which, n, of, &earlier, &mut into, work)?;
        }
        at += which.len(n);
    }
    Ok(())
}

/// What S and A are built from, on gpu0: f_tu (`n_act²`), d1′ (`n_act²`)
/// and d2′ (`n_act⁴`, empty where A reads none).
struct Connected<'a> {
    f_act: Part<'a, f64>,
    d1: Part<'a, f64>,
    d2: Part<'a, f64>,
}

/// S and A of `class` (the module's "A"), row-major `d × d`, into `s` and
/// `a`, and the metric's intermediates of the state into `made`, from
/// `of` (the state's) and `connected`; `work` the builds' scratch
/// ([`build_len`]).
#[track_caller]
fn build(
    gpu: &GpuResources,
    class: Class,
    of: &EnergyInputs<'_>,
    connected: &Connected<'_>,
    made: &mut impl DeviceSliceMut<f64>,
    (s, a): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let f_act = connected.f_act;
    let n = f_act.len().isqrt();
    let on = gpu.stream();
    let list = metric(class);
    let made_len: usize = list.iter().map(|m| m.len(n)).sum();
    let last = list.last().map_or(0, |m| m.len(n));
    let (mut primed, mut rest) = split_at_mut(work, made_len);
    let over = EnergyInputs {
        dm1: connected.d1,
        dm2: connected.d2,
        ..*of
    };
    make_list(gpu, list, n, (of, false), made, &mut rest)?;
    make_list(gpu, list, n, (&over, true), &mut primed, &mut rest)?;
    let (made, primed) = (
        part(&*made, made_len - last, last),
        part(&primed, made_len - last, last),
    );
    // S and A's first two terms, regrouped as PC's solve regroups.
    match class {
        Class::Srsi => {
            on.copy_device(s, &of.dm1)?;
            on.copy_device(a, &connected.d1)?;
        }
        Class::Srs => {
            // S[pq, ab] = rm2[p, q, b, a].
            let from = Block::whole(&[n; 4]).permuted(&[0, 1, 3, 2]);
            let to = Block::whole(&[n; 4]);
            permute(gpu, 1.0, (&made, &from), 0.0, (s, &to))?;
            permute(gpu, 1.0, (&primed, &from), 0.0, (a, &to))?;
        }
        _ => {
            on.copy_device(s, &made)?;
            on.copy_device(a, &primed)?;
        }
    }
    // The dressing over S's columns. The last label: row-major
    // A[·, b] += s Σ_w S[·, w] f[w, b], column-major f Sᶜ over S's
    // d² / n_act rows. Srs's and Sij's first: per row P of S,
    // A[P, a, b] += s Σ_w S[P, w, b] f[w, a], column-major S_Pᶜ f, a
    // strided batch over P. In range: d² fits the dispatch (`connect`).
    let signs = labels(class);
    let d = s.len().isqrt();
    let (ni, di, rows) = (n as i32, d as i32, (d * d / n) as i32);
    let s = part(&*s, 0, d * d);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        rows,
        ni,
        signs[signs.len() - 1],
        &f_act,
        ni,
        &s,
        ni,
        1.0,
        a,
        ni,
    )?;
    if signs.len() == 2 {
        let n2 = (n * n) as i64;
        gpu.gemm_strided_batched(
            OP_N, OP_N, ni, ni, ni, signs[0], &s, ni, n2, &f_act, ni, 0, 1.0, a, ni, n2, di,
        )?;
    }
    Ok(())
}

/// S and A of `class` for the state `inputs` (the module's "A"), each
/// row-major `d × d` into the head of `s` and `a`, A unsymmetrized, on
/// `gpu`'s stream over `scratch` ([`block_scratch`]'s doubles); δ goes up
/// through `host`, at least `n_act²` doubles. Sijrs, and a class with no
/// active orbital, has no block: nothing is written.
///
/// # Errors
/// `InvalidConfig` for Sr, Si or Sir, whose A reads dm4f, or for
/// `scratch` under [`block_scratch`]'s; an intermediate's, a permute's, a
/// copy's, a gemv's or a gemm's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!reads_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and Srs's and Sij's dm3 n_act⁶"
)]
#[debug_requires(
    le!(pc::sizes(class, &inputs.space.counts).0.pow(2), s.len())
        && le!(pc::sizes(class, &inputs.space.counts).0.pow(2), a.len()),
    "S and A hold d²"
)]
#[track_caller]
pub fn class_block<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    host: &mut Option<H>,
    s: &mut impl DeviceSliceMut<f64>,
    a: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let c = inputs.space.counts;
    let need = block_scratch(class, &c)?;
    if need == 0 {
        return Ok(());
    }
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its block's scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (n, d) = (c.act, pc::sizes(class, &c).0);
    let (mut front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    let (mut made, mut work) = split_at_mut(&mut rest, made_len(class, n));
    fill_front(gpu, class, inputs, host, &mut front)?;
    let (of, connected) = read_front(class, inputs, &front);
    let (mut s, mut a) = (part_mut(s, 0, d * d), part_mut(a, 0, d * d));
    build(
        gpu,
        class,
        &of,
        &connected,
        &mut made,
        (&mut s, &mut a),
        &mut work,
    )
}

/// `class`'s uncoupled energy, cut and amplitudes for the state `inputs`
/// on gpu0 (the module's "The denominators"): S and A built
/// ([`class_block`]'s), PC's solve with A in K's place, then the
/// right-hand side walked over the external slabs of [`Inputs::blocks`],
/// `batch` of the class's batch axis at a time, each read back through
/// `host` and finished as PC's finish, `E = −c Σ_tk y_tk² / (λ_k + Δ_t)`
/// (Sijr's and Srsi's `2 y_t² − y_t y_t′`). PC's [`ClassEnergy`] with K
/// read as A: U is A's eigenbasis over S's kept range, `d × m`
/// column-major, and `g_tk = y_tk / (λ_k + Δ_t)` the amplitudes over U's
/// columns, the tuples in PC's order, the first-order amplitudes −g.
/// Sijrs's is SC's energy over the canonical orbital energies alone, its
/// U and amplitudes empty. `scratch` and `host` hold [`class_scratch`]'s
/// doubles at syevd's work over the class's orders, which this queries on
/// `gpu`; `info` and `host_info` one `i32` each, the eigensolves' flag.
///
/// # Errors
/// `InvalidConfig` for Sr, Si or Sir, whose A reads dm4f, for `scratch`
/// or `host` under [`class_scratch`]'s, or a contraction past the BLAS's 32-bit
/// dispatch, before anything is enqueued; `Numerical` naming the class
/// for a failed eigensolve, a metric with no positive eigenvalue, an
/// intruder or a denominator at round-off (PC's "Poles, not signs"); an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's
/// failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!reads_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and Srs's and Sij's dm3 n_act⁶"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[allow(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    built(class)?;
    let c = inputs.space.counts;
    let (n, (d, extent)) = (c.act, pc::sizes(class, &c));
    let zero = ClassEnergy {
        energy: 0.0,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    };
    if empty(class, &c) {
        return Ok(zero);
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let plan = fit(class, &c, batch, lwork, (scratch.len(), host_len))?;
    let (mut front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    fill_front(gpu, class, inputs, host, &mut front)?;
    let (of, connected) = read_front(class, inputs, &front);
    if class == Class::Sijrs {
        let batch = Batch::Width(plan.step);
        let sijrs = sc::class_energy(gpu, class, &c, &inputs.blocks, &of, batch, host, &mut rest)
            .map_err(|e| e.with_context("caspt2"))?;
        return Ok(ClassEnergy {
            energy: sijrs.energy,
            ..zero
        });
    }

    let list = metric(class);
    let (mut made, mut rest) = split_at_mut(&mut rest, made_len(class, n));
    let (mut s, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t, mut region) = split_at_mut(&mut rest, d * d);
    build(
        gpu,
        class,
        &of,
        &connected,
        &mut made,
        (&mut s, &mut a),
        &mut region,
    )?;

    // PC's solve, A read where it reads K: its metric from the made
    // intermediates (Srsi's dm1 from the state), its K from A.
    let mut walk = Walk {
        gpu,
        counts: &c,
        inputs: &of,
        host,
        host_info,
    };
    let (made, a) = (part(&made, 0, made.len()), part(&a, 0, d * d));
    let get = |which: Intermediate| {
        if which == dyall(class) {
            return a;
        }
        let at: usize = list
            .iter()
            .take_while(|m| **m != which)
            .map(|m| m.len(n))
            .sum();
        part(&made, at, which.len(n))
    };
    let solved = walk
        .solve_class(
            class,
            &get,
            d,
            0.0,
            (&mut t, &mut part_mut(&mut s, 0, 0)),
            &mut region,
            true,
            info,
        )
        .map_err(|e| e.with_context("caspt2"))?;

    // The walk: each batch's slabs contracted against T into y, read back
    // and finished.
    let m = solved.lambda.len();
    let td = pc::t_dims(class, n, m);
    let tb = (part(&t, 0, d * m), Block::whole(&td));
    let shares = pc::shares(class);
    let energies = (of.e_core, of.e_virt);
    let mut energy = 0.0;
    let mut poles = Poles::new();
    #[allow(
        clippy::disallowed_methods,
        reason = "the class's amplitudes, returned whole; sized once"
    )]
    let mut g = Vec::with_capacity(pc::tuples(class, &c, extent) * m);
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + plan.step).min(extent);
        let nb = b1 - b0;
        let count = pc::tuples(class, &c, nb) * m;
        let out = Block::whole(&pc::y_dims(class, &c, nb, m));
        let (mut y, mut rest) = split_at_mut(&mut region, shares * count);
        for &(block, spec, share, _) in pc::walked(class) {
            let dims = pc::slab_dims(block, &c, nb);
            let len = dims.iter().product();
            let (mut x, mut work) = split_at_mut(&mut rest, len);
            slab(gpu, &c, &inputs.blocks, block, b0..b1, &mut x, &mut work)?;
            let x = (part(&x, 0, len), Block::whole(&dims));
            let mut ys = part_mut(&mut y, share * count, count);
            let to = (&mut ys, &out);
            contract(
                gpu,
                1.0,
                spec,
                (&x.0, &x.1),
                (&tb.0, &tb.1),
                0.0,
                to,
                &mut work,
            )?;
        }
        let lambda = &solved.lambda[..];
        let (energy, poles, g) = (&mut energy, &mut poles, &mut g);
        walk.read(&part(&y, 0, shares * count), |y| {
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            finish_over(
                &c,
                energies,
                class,
                (b0, b1),
                y,
                lambda,
                energy,
                Some(&mut push),
                None,
                poles,
            );
        })?;
        b0 = b1;
    }
    poles
        .check(class, d)
        .map_err(|e| e.with_context("caspt2"))?;
    Ok(ClassEnergy {
        energy,
        dropped: solved.dropped,
        cut: solved.cut,
        kept: solved.kept,
        u: solved.u,
        g,
    })
}
