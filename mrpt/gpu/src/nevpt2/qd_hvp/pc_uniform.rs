//! Computes the uniform perturber space's product and its Schur lift, every
//! pair's stacked pencil a class at once.
//!
//! **The uniform space** ([`pc_effective_hamiltonian_uniform_hvp`],
//! `docs/nevpt2.md`, "The uniform perturber space") has one stacked
//! pencil a class for every pair, so its tangent is each class's
//! [`uniform_class_hvp`] over every pair at once, then Sijrs's at tr W,
//! then the uniform reverse's last pass, h̄ through the model space's
//! Hamiltonian, differentiated: bilinear, so the classes' h̄ tangent
//! through the point's RDMs and integrals and the base h̄ through the
//! direction's.
//!
//! Its Schur lift is [`pc_effective_hamiltonian_uniform_lifts`], per
//! direction and class with a solve: [`class_uniform_lift`] of the stacked
//! metric along the same root-set path, each pair (M, N)'s RDMs' first
//! derivative the QD builders' tangent's pair and its second
//!
//! ```text
//! Γ″_MN = Γ(K u_M, c_N) + Γ(c_M, K u_N) + 2 Γ(u_M, u_N),
//! ```
//!
//! K u as above. The stack is every model state's, whatever W weighs it.
//! It has **no bra overlap**: each root's right-hand side is the stacked
//! metric's own column block (`crate::nevpt2::pc`, "The uniform solve"), so a
//! mode v(t) of S(t) at λ(t) reaches root M's rows as `v(t)ᵀ S(t)_{·M} =
//! λ(t) v_M(t)`, of the lift's own order, and a dropped lifted mode costs a
//! coupling O(λ), the single-state order, not Eq. `qd-pcfail`'s O(h). The
//! refusal is then t*'s alone, per direction and class, the caller's, as at
//! one root, and no direction needs a partner.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::multipliers::Dotted;
use super::pc::NO_LIFT;
use super::walk_parts::{SijrsLine, in_dispatch, sijrs_at_trace};
use crate::class;
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::pc_adjoint::{Held, HeldPool};
use crate::nevpt2::pc_hvp::{
    Rotation, UNIFORM_SLABS, uniform_class_hvp, uniform_hvp_scratch, uniform_slab_lens,
};
use crate::nevpt2::pc_lift::{Lift, class_uniform_lift, kept_refusal, uniform_lift_scratch};
use crate::nevpt2::qd::states;
use crate::nevpt2::qd_adjoint::active_hamiltonian;
use crate::nevpt2::sc::walked;
use crate::nevpt2::sc_adjoint::joined;

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_uniform_hvp`] takes over `counts` for
/// `states` states at `batch`, `lwork` as [`uniform_hvp_scratch`]'s.
///
/// They are the more of the classes' product's and Sijrs's
/// ([`crate::nevpt2::sc_hvp::hvp_scratch`]'s); pinned, beside those, h2e's
/// `n_act⁴` for the model space's Hamiltonian.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_hvp::uniform_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (all, pinned) =
///     pc_effective_hamiltonian_uniform_hvp_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// let (class, _) = uniform_hvp_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(all >= class && pinned >= 81);
/// ```
///
/// # Errors
/// [`uniform_hvp_scratch`]'s and [`crate::nevpt2::sc_hvp::hvp_scratch`]'s.
pub fn pc_effective_hamiltonian_uniform_hvp_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let (device, pinned) = uniform_hvp_scratch(counts, states, batch, lwork)?;
    let (sd, sp) = super::sc_hvp::hvp_scratch(Class::Sijrs, counts, batch)?;
    Ok((device.max(sd), pinned.max(sp).max(counts.act.pow(4))))
}

/// Builds the tangent of the uniform PC-QD-NEVPT2's couplings' bars along
/// each of `directions` (`docs/nevpt2.md`, "The uniform perturber space";
/// `docs/nevpt2_hessian.md`, "The QD Hessian").
///
/// It is the tangent of every bar
/// [`pc_effective_hamiltonian_uniform_adjoint`](crate::nevpt2::qd_adjoint::pc_effective_hamiltonian_uniform_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n symmetric) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given, a
/// transition entry's f3ca and f3ac its pair's) at `floor`, each added
/// onto as that reverse pass lays them. Direction u is its blocks' and
/// every pair's entry's, in `pairs`' order, its bars `bars[u n²..(u + 1)
/// n²]`, one set a pair, and its Λ's `lambdas.0[u]`.
///
/// It is the reverse pass's two parts differentiated. **The classes**:
/// each with a solve by
/// [`uniform_class_hvp`](crate::nevpt2::pc_hvp::uniform_class_hvp) with the kept
/// span's rotation ([`Rotation::In`], as PC-QD always takes it) at h =
/// diag of [`active_hamiltonian`](crate::nevpt2::qd_adjoint::active_hamiltonian)'s
/// over `pairs` along the diagonal of its tangent, then Sijrs at tr W.
/// **h̄ through h_rs**, bilinear in the active integrals and each pair's
/// dm1 and dm2: the classes' tangent of h̄ through `pairs`' fields, and
/// `h_bar`, the base walks' h̄, through the direction's. The off-diagonal
/// of h and of its tangent is taken as zero: at the CASCI roots h is
/// diag(E), and along the QD Hessian's total tangents ⟨c_s|H|c_r⟩ stays
/// zero to first order, so the product is E\[W\]'s along a direction
/// whose ḣ is diagonal: a turning frame's tangent is not taken.
///
/// `bases` is the eight base walks, in [`Class::ALL`]'s order, of
/// [`uniform_class_walk`](crate::nevpt2::pc_adjoint::uniform_class_walk) at
/// `pairs`, that h and `w`, `floor` and its report on (Sijrs's and a
/// class with no perturber's unread), and `h_bar` the h̄ they laid,
/// summed: the walk backwards that gives the bars at the point keeps
/// them, so no walk runs twice. **A stack kept below
/// [`KEPT`](crate::nevpt2::pc_lift::KEPT)** of its metric's largest eigenvalue in
/// a class with a solve is refused before anything is enqueued, naming
/// the class. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_uniform_hvp_scratch`]'s doubles at syevd's
/// work over every order up to `n · max(n_act³, 2 n_act²)`, `info` and
/// `host_info` one `i32` each, and `pool`
/// [`pc_effective_hamiltonian_uniform_hvp_pool`]'s slabs, every one back
/// in it by the return.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n
/// for any n ≥ 1, `w` or `h_bar` not n² long, no direction, a direction
/// not n² entries, `bars` not n² a direction, `lambdas` not one a
/// direction or `bases` not eight; `Numerical`, before anything is
/// enqueued, for a stack kept below [`KEPT`](crate::nevpt2::pc_lift::KEPT);
/// [`active_hamiltonian`](crate::nevpt2::qd_adjoint::active_hamiltonian)'s,
/// [`uniform_class_hvp`](crate::nevpt2::pc_hvp::uniform_class_hvp)'s, the first
/// class's to fail, Sijrs's walks' and a permute's.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "h and its tangent's diagonals and h̄'s tangent, n² doubles on the host"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_uniform_hvp<B, D, H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    (batch, floor): (Batch, f64),
    (bases, h_bar, pool): (&[Held<B>], &[f64], &HeldPool),
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Status
where
    B: Deref<Target = [f64]>,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = pairs.len().isqrt();
    let (nn, m) = (pairs.len(), directions.len());
    if n == 0
        || n * n != nn
        || w.len() != nn
        || h_bar.len() != nn
        || m == 0
        || bars.len() != m * nn
        || lambdas.len() != m
        || directions.iter().any(|(_, d)| d.len() != nn)
        || bases.len() != Class::ALL.len()
    {
        return Err(Error::config(format!(
            "{UNIFORM_WHO}: n × n pairs take W and h̄ of n² and, per direction, n² entries, n² \
             bar sets and one Λ, at least one direction, and eight base walks; given {nn} pairs, \
             W of {}, h̄ of {}, {m} directions, {} bar sets, {} Λs and {} base walks",
            w.len(),
            h_bar.len(),
            bars.len(),
            lambdas.len(),
            bases.len()
        )));
    }
    // A stack kept below 1e-10 has no second derivative: refused before
    // anything is enqueued.
    for (x, &class) in Class::ALL.iter().enumerate() {
        if class != Class::Sijrs && walked(class, counts) {
            kept_refusal(class, &bases[x], None).map_err(|e| e.with_context(UNIFORM_WHO))?;
        }
    }
    let diagonal = |x: Vec<f64>| -> Vec<f64> {
        (0..nn)
            .map(|at| if at % (n + 1) == 0 { x[at] } else { 0.0 })
            .collect()
    };
    let h = diagonal(active_hamiltonian(gpu, pairs, host)?);
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let trace: f64 = (0..n).map(|j| w[j * (n + 1)]).sum();
    let mut work = part_mut(scratch, 0, scratch.len());
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let set = &mut bars[u * nn..(u + 1) * nn];
        let lambda = &mut lambdas[u];
        // ḣ, bilinear in the integrals and each pair's dm1 and dm2: its
        // integrals' share at the point's RDMs and its RDMs' at the
        // point's integrals.
        let mut along_fields = pairs.to_vec();
        along_fields[0].h1e = dot_entries[0].h1e;
        along_fields[0].h2e = dot_entries[0].h2e;
        let along_rdms: Vec<EnergyInputs<'_>> = pairs
            .iter()
            .zip(dot_entries)
            .map(|(p, d)| EnergyInputs {
                dm1: d.dm1,
                dm2: d.dm2,
                ..*p
            })
            .collect();
        let of_fields = active_hamiltonian(gpu, &along_fields, host)?;
        let of_rdms = active_hamiltonian(gpu, &along_rdms, host)?;
        let h_dot = diagonal(of_fields.iter().zip(&of_rdms).map(|(a, b)| a + b).collect());
        let dot_refs: Vec<&EnergyInputs<'_>> = dot_entries.iter().collect();
        let mut h_bar_dot = vec![0.0; nn];
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class == Class::Sijrs || !walked(class, counts) {
                continue;
            }
            uniform_class_hvp(
                gpu,
                class,
                counts,
                blocks,
                &refs,
                (&h, w),
                (dot_blocks, &dot_refs, &h_dot),
                (batch, floor, Rotation::In),
                (&bases[x], pool),
                set,
                &mut h_bar_dot,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                &mut *info,
            )
            .map_err(|e| e.with_context(UNIFORM_WHO))?;
        }
        if walked(Class::Sijrs, counts) {
            let line = SijrsLine::new(counts, blocks, dot_blocks, batch, frozen, trace);
            sijrs_at_trace(
                gpu,
                &line,
                Dotted {
                    at: &pairs[0],
                    dot: &dot_entries[0],
                },
                &mut joined(&mut set[0], None),
                &mut *lambda,
                host,
                &mut work,
            )?;
        }
        through_h(gpu, &pairs[0], pairs, &h_bar_dot, set, host)?;
        through_h(gpu, &dot_entries[0], dot_entries, h_bar, set, host)?;
    }
    Ok(())
}

const UNIFORM_WHO: &str = "nevpt2::pc_effective_hamiltonian_uniform_hvp";

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`pc_effective_hamiltonian_uniform_hvp`] lends a class's rows and held
/// sets from (`docs/nevpt2_hessian.md`, "What it holds").
///
/// Over `counts` at `roots` roots they are two of every root's rows and
/// five of the stack's `(roots d)²`, each the largest class's at `m =
/// roots · d` kept modes, the classes' products running one at a time. A
/// step's `mem_budget` makes each through its `Budget`; every call hands
/// them back by its return, so one pool serves the calls in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let slabs: Vec<usize> = pc_effective_hamiltonian_uniform_hvp_pool(&counts, 2).collect();
/// // Sr's and Si's metrics are n_act³ on a side, stacked twice.
/// assert_eq!(slabs[2..], [54 * 54; 5]);
/// assert_eq!(slabs.len(), 7);
/// ```
pub fn pc_effective_hamiltonian_uniform_hvp_pool(
    counts: &Counts,
    roots: usize,
) -> impl Iterator<Item = usize> {
    let (rows, square) = Class::ALL
        .into_iter()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .map(|c| uniform_slab_lens(c, counts, roots))
        .fold((0, 0), |(r, q), (x, y)| (r.max(x), q.max(y)));
    std::iter::repeat_n(rows, UNIFORM_SLABS.0)
        .chain(std::iter::repeat_n(square, UNIFORM_SLABS.1))
        .filter(|&len| len > 0)
}

/// `h_bar` (n × n) through h_rs = ½ (a_rs + a_sr), a_rs = ⟨h1e − ½ K,
/// dm1_rs⟩ + ½ ⟨(tu|vw), dm2_rs⟩, `K_ps = Σ_k (pk|ks)`, added onto `bars`
/// as the uniform reverse lays its h̄: onto the first set's h1e and h2e
/// bars from each of `dms`' dm1 and dm2, and onto pair (r, s)'s dm1 and
/// dm2 bars from `fields`' h1e and h2e. The map is bilinear, so at the
/// point's `fields` and `dms` it is the reverse's last pass, and at a
/// direction's its tangent at a fixed h̄.
///
/// # Errors
/// A copy's or a permute's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[expect(
    clippy::disallowed_macros,
    reason = "K and Σ h̄ dm1, n_act² doubles on the host"
)]
#[track_caller]
fn through_h<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    fields: &EnergyInputs<'_>,
    dms: &[EnergyInputs<'_>],
    h_bar: &[f64],
    bars: &mut [EnergyBars<'_>],
    host: &mut Option<H>,
) -> Status {
    let n = dms.len().isqrt();
    let a = fields.h1e.len().isqrt();
    let h2e = read(gpu, host, &fields.h2e)?;
    // K_ps = Σ_k h2e[p, k, k, s].
    let k: Vec<f64> = (0..a * a)
        .map(|ps| {
            let (p, s) = (ps / a, ps % a);
            (0..a).map(|x| h2e[((p * a + x) * a + x) * a + s]).sum()
        })
        .collect();
    let square = Block::whole(&[a, a]);
    let four = Block::whole(&[a; 4]);
    let swapped = four.permuted(&[0, 2, 1, 3]);
    let mut dm1_sum = vec![0.0; a * a];
    for (at, pair) in dms.iter().enumerate() {
        let e_bar = 0.5 * (h_bar[at] + h_bar[(at % n) * n + at / n]);
        let first = &mut bars[0];
        permute(
            gpu,
            e_bar,
            (&pair.dm1, &square),
            1.0,
            (&mut first.h1e, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.dm2, &swapped),
            1.0,
            (&mut first.h2e, &four),
        )?;
        let mine = &mut bars[at];
        permute(
            gpu,
            e_bar,
            (&fields.h1e, &square),
            1.0,
            (&mut mine.dm1, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&fields.h2e, &swapped),
            1.0,
            (&mut mine.dm2, &four),
        )?;
        let dm1 = read(gpu, host, &pair.dm1)?;
        for (sum, d) in dm1_sum.iter_mut().zip(&dm1) {
            *sum += e_bar * d;
        }
        let mut bar = read(gpu, host, &mine.dm1)?;
        for (b, k) in bar.iter_mut().zip(&k) {
            *b -= 0.5 * e_bar * k;
        }
        put(gpu, host, &mut mine.dm1, bar.into_iter())?;
    }
    let first = &mut bars[0];
    let mut bar = read(gpu, host, &first.h2e)?;
    for (at, b) in bar.iter_mut().enumerate() {
        let (p, q, r, s) = (at / a.pow(3), (at / (a * a)) % a, (at / a) % a, at % a);
        if q == r {
            *b -= 0.5 * dm1_sum[p * a + s];
        }
    }
    put(gpu, host, &mut first.h2e, bar.into_iter())
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_uniform_lifts`] takes over `counts` for
/// `states` roots of `dim` determinants.
///
/// `lwork` is syevd's work over every order up to the stacks'. They are
/// every pair's second RDM derivative and one more set, the generators' U
/// and K U, three `n × n` coefficient blocks, then the larger of
/// `trans_rdm3`'s one-determinant tile and the largest
/// [`uniform_lift_scratch`].
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_lift::uniform_lift_scratch;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_lifts_scratch;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, _) = pc_effective_hamiltonian_uniform_lifts_scratch(&counts, 9, 2, 64).unwrap();
/// assert!(device > uniform_lift_scratch(Class::Sr, &counts, 2, 64).unwrap().0);
/// ```
///
/// # Errors
/// [`uniform_lift_scratch`]'s.
pub fn pc_effective_hamiltonian_uniform_lifts_scratch(
    counts: &Counts,
    dim: usize,
    states: usize,
    lwork: usize,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let (mut lift, mut pinned) = (rdm3_scratch_len(n, dim, 1, Parity::None), states * states);
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        let (d, p) = uniform_lift_scratch(class, counts, states, lwork)?;
        lift = lift.max(d);
        pinned = pinned.max(p);
    }
    let rdms = n.pow(2) + n.pow(4) + n.pow(6);
    Ok((
        (states * states + 1) * rdms + 2 * dim * states + 3 * states * states + lift,
        pinned,
    ))
}

/// Returns each direction's Schur lifts over the uniform space (the
/// module's "PC-QD", "The uniform space"), each class at its index in
/// [`Class::ALL`].
///
/// They are, per direction and class with a solve, [`class_uniform_lift`]
/// of the stacked metric at `pairs` (n × n row-major, bra M, ket N, as
/// [`pc_effective_hamiltonian_uniform_hvp`]'s) at `floor`, along the root
/// set's path c_r(t) = e^{tK} c_r. `roots` is the model states c_r, `dim ×
/// n` column-major and orthonormal, and direction u is its n² entries'
/// tangents in `pairs`' layout (dm1, dm2 and dm3 alone read), each pair's
/// Γ′, and its raw ċ, laid as `roots`; each pair's Γ″ is formed here.
/// `strings` are the CI's α and β strings. Sijrs's, a class with no
/// perturber's, and every class of a direction that moves the root set
/// only at round-off (each |u_r|² at most `dim ε²` of the largest |ċ_r|²)
/// are no lift. [`Lift::lift`] and [`Lift::step`] are along the direction
/// as given, in its own units. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_uniform_lifts_scratch`]'s doubles at syevd's
/// work over every order up to the stacks', `info` and `host_info` one
/// `i32` each. It synchronizes at each read back.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n,
/// `roots` not n vectors, a direction not n² entries or its ċ not `roots`'
/// length, or a `scratch` or `host` under its size; [`class_uniform_lift`]'s,
/// a stack kept below [`KEPT`](crate::nevpt2::pc_lift::KEPT) among them, naming the
/// class; `trans_rdm3`'s.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "small scratch: the report and the n × n coefficient blocks per direction"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_uniform_lifts<H, I>(
    gpu: &GpuResources,
    (counts, strings): (&Counts, (&DeviceStringSet, &DeviceStringSet)),
    pairs: &[EnergyInputs<'_>],
    floor: f64,
    roots: Part<'_, f64>,
    directions: &[(&[EnergyInputs<'_>], Part<'_, f64>)],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Result<Vec<[Lift; 8]>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(UNIFORM_LIFT_WHO, &given)?;
    let dim = roots.len() / n;
    let lengths = LiftLengths {
        roots: roots.len(),
        scratch: scratch.len(),
        host: host.as_ref().map_or(0, HostSlice::len),
        info: info.len(),
    };
    uniform_lift_extents(gpu, counts, n, &lengths, directions)?;
    let act = counts.act;
    let lens = [act * act, act.pow(4), act.pow(6)];
    let rdms: usize = lens.iter().sum();
    let (di, ni) = (
        in_dispatch(UNIFORM_LIFT_WHO, dim)?,
        in_dispatch(UNIFORM_LIFT_WHO, n)?,
    );
    let (second, mut rest) = split_at_mut(scratch, n * n * rdms);
    let (other, mut rest) = split_at_mut(&mut rest, rdms);
    let (gens, mut rest) = split_at_mut(&mut rest, dim * n);
    let (ku, mut rest) = split_at_mut(&mut rest, dim * n);
    let (gram, mut rest) = split_at_mut(&mut rest, n * n);
    let (cu, mut rest) = split_at_mut(&mut rest, n * n);
    let (coef, work) = split_at_mut(&mut rest, n * n);
    let point = UniformLifts {
        gpu,
        counts,
        strings,
        pairs,
        refs: pairs.iter().collect(),
        floor,
        roots,
        n,
        dim,
        di,
        ni,
        lens,
    };
    let mut tenants = LiftTenants {
        host,
        host_info,
        info,
        second,
        other,
        gens,
        ku,
        gram,
        cu,
        coef,
        work,
    };
    let mut out = Vec::with_capacity(directions.len());
    for &(entries, c_dot) in directions {
        let mut lifts = [NO_LIFT; 8];
        if point.generators(&c_dot, &mut tenants)? {
            point.seconds(&mut tenants)?;
            point.classes(entries, &mut tenants, &mut lifts)?;
        }
        out.push(lifts);
    }
    Ok(out)
}

/// The lengths [`pc_effective_hamiltonian_uniform_lifts`] is given, as its
/// refusal reads them.
struct LiftLengths {
    /// The roots' doubles.
    roots: usize,
    /// The scratch's doubles.
    scratch: usize,
    /// The host end's doubles, none taken as 0.
    host: usize,
    /// The solver's status' `i32`s.
    info: usize,
}

/// Refuses roots, directions, a scratch or a host end that are not `n`
/// states' uniform lifts'.
fn uniform_lift_extents(
    gpu: &GpuResources,
    counts: &Counts,
    n: usize,
    given: &LiftLengths,
    directions: &[(&[EnergyInputs<'_>], Part<'_, f64>)],
) -> Status {
    let dim = given.roots / n;
    let big = Class::ALL
        .iter()
        .filter(|&&c| c != Class::Sijrs)
        .map(|&c| n * class::sizes(c, counts).0)
        .max()
        .unwrap_or(1);
    let lwork = syevd_lwork(1..=big.max(1), |k| gpu.syevd_lwork(k))?;
    let (need, pinned) = pc_effective_hamiltonian_uniform_lifts_scratch(counts, dim, n, lwork)?;
    let room = given.host;
    if dim * n != given.roots
        || dim == 0
        || directions
            .iter()
            .any(|(e, c)| e.len() != n * n || c.len() != given.roots)
        || given.scratch < need
        || room < pinned
        || given.info == 0
    {
        return Err(Error::config(format!(
            "{UNIFORM_LIFT_WHO}: {n} states take {} roots' doubles and, per direction, {} \
             entries and a ċ of the roots' length, a scratch of {need} and a host end of \
             {pinned}; given {} roots' doubles, a scratch of {} and a host end of {room}",
            n * dim.max(1),
            n * n,
            given.roots,
            given.scratch
        )));
    }
    Ok(())
}

/// What every direction's lift of
/// [`pc_effective_hamiltonian_uniform_lifts`] reads: the point, the root
/// set and the extents.
struct UniformLifts<'a> {
    /// The guard.
    gpu: &'a GpuResources,
    /// The spaces.
    counts: &'a Counts,
    /// The CI's α and β strings.
    strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The point's entries, n × n row-major.
    pairs: &'a [EnergyInputs<'a>],
    /// `pairs`, each borrowed.
    refs: Vec<&'a EnergyInputs<'a>>,
    /// The metric's floor.
    floor: f64,
    /// The model states, `dim × n` column-major.
    roots: Part<'a, f64>,
    /// The states.
    n: usize,
    /// The determinants.
    dim: usize,
    /// `dim` as the BLAS takes it.
    di: i32,
    /// `n` as the BLAS takes it.
    ni: i32,
    /// dm1's, dm2's and dm3's doubles.
    lens: [usize; 3],
}

/// The host ends and the carved scratch of
/// [`pc_effective_hamiltonian_uniform_lifts`].
struct LiftTenants<'a, 's, H, I, N> {
    /// The doubles' host end.
    host: &'a mut Option<H>,
    /// The solver's status' host end.
    host_info: &'a mut Option<I>,
    /// The solver's status.
    info: &'a mut N,
    /// Every pair's Γ″: dm1, dm2 and dm3, pair after pair.
    second: PartMut<'s, f64>,
    /// One more set of RDMs.
    other: PartMut<'s, f64>,
    /// The generators' U, `dim × n`.
    gens: PartMut<'s, f64>,
    /// K U, `dim × n`.
    ku: PartMut<'s, f64>,
    /// An n × n product, read back.
    gram: PartMut<'s, f64>,
    /// Cᵀ U, n × n.
    cu: PartMut<'s, f64>,
    /// An n × n coefficient block, written from the host.
    coef: PartMut<'s, f64>,
    /// `trans_rdm3`'s and the lifts' scratch.
    work: PartMut<'s, f64>,
}

impl UniformLifts<'_> {
    /// Forms the generators' U = Ċ − C sym(Cᵀ Ċ) of the raw `c_dot` and,
    /// where the direction moves the root set past its round-off, K U;
    /// returns whether it does.
    #[track_caller]
    fn generators<H, I, N>(
        &self,
        c_dot: &Part<'_, f64>,
        t: &mut LiftTenants<'_, '_, H, I, N>,
    ) -> Result<bool>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            n,
            dim,
            di,
            ni,
            ..
        } = *self;
        let roots = &self.roots;
        // U = Ċ − C sym(Cᵀ Ċ): the generators' u_r.
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            c_dot,
            di,
            0.0,
            &mut t.gram,
            ni,
        )?;
        let g = read(gpu, t.host, &t.gram)?;
        let sym = (0..n * n).map(|k| 0.5 * (g[k] + g[(k % n) * n + k / n]));
        put(gpu, t.host, &mut t.coef, sym)?;
        gpu.stream().copy_device(&mut t.gens, c_dot)?;
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            ni,
            ni,
            -1.0,
            roots,
            di,
            &t.coef,
            ni,
            1.0,
            &mut t.gens,
            di,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            c_dot,
            di,
            c_dot,
            di,
            0.0,
            &mut t.gram,
            ni,
        )?;
        let raw = read(gpu, t.host, &t.gram)?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, roots, di, &t.gens, di, 0.0, &mut t.cu, ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            &t.gens,
            di,
            &t.gens,
            di,
            0.0,
            &mut t.gram,
            ni,
        )?;
        let (cu_h, uu_h) = (read(gpu, t.host, &t.cu)?, read(gpu, t.host, &t.gram)?);
        // A direction that moves the root set only at its round-off has
        // no path.
        let largest = |m: &[f64]| (0..n).map(|r| m[r + r * n]).fold(0.0, f64::max);
        if largest(&uu_h) <= f64::EPSILON.powi(2) * dim as f64 * largest(&raw) {
            return Ok(false);
        }
        // K U = U A − C B: A = Cᵀ U, B_rN = ξ_r·u_N = (Uᵀ U − Aᵀ A)_rN.
        let b = (0..n * n).map(|k| {
            let (r, col) = (k % n, k / n);
            uu_h[k]
                - (0..n)
                    .map(|s| cu_h[s + r * n] * cu_h[s + col * n])
                    .sum::<f64>()
        });
        put(gpu, t.host, &mut t.coef, b)?;
        gpu.gemm(
            OP_N, OP_N, di, ni, ni, 1.0, &t.gens, di, &t.cu, ni, 0.0, &mut t.ku, di,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, ni, ni, -1.0, roots, di, &t.coef, ni, 1.0, &mut t.ku, di,
        )?;
        Ok(true)
    }

    /// Forms every pair (M, N)'s Γ″ = Γ(K u_M, c_N) + Γ(c_M, K u_N) + 2
    /// Γ(u_M, u_N) in `t.second`.
    #[track_caller]
    fn seconds<H, I, N>(&self, t: &mut LiftTenants<'_, '_, H, I, N>) -> Status {
        let Self {
            gpu, n, dim, lens, ..
        } = *self;
        let rdms: usize = lens.iter().sum();
        for p in 0..n * n {
            let _pair = scope!("pair Γ″");
            let (m, k) = (p / n, p % n);
            let (c_m, c_k) = (
                part(&self.roots, m * dim, dim),
                part(&self.roots, k * dim, dim),
            );
            let (u_m, u_k) = (part(&t.gens, m * dim, dim), part(&t.gens, k * dim, dim));
            let (ku_m, ku_k) = (part(&t.ku, m * dim, dim), part(&t.ku, k * dim, dim));
            let mut slot = part_mut(&mut t.second, p * rdms, rdms);
            for (x, (bra, ket)) in [(&ku_m, &c_k), (&c_m, &ku_k), (&u_m, &u_k)]
                .into_iter()
                .enumerate()
            {
                let (mut g1, mut rest) = split_at_mut(&mut t.other, lens[0]);
                let (mut g2, mut g3) = split_at_mut(&mut rest, lens[1]);
                trans_rdm3(
                    gpu,
                    self.strings,
                    (bra, ket),
                    (Parity::None, Parity::None),
                    (&mut g1, &mut g2, &mut g3),
                    &mut t.work,
                )?;
                if x == 0 {
                    gpu.stream().copy_device(&mut slot, &t.other)?;
                } else {
                    let whole = Block::whole(&[rdms]);
                    let alpha = if x == 1 { 1.0 } else { 2.0 };
                    permute(gpu, alpha, (&t.other, &whole), 1.0, (&mut slot, &whole))?;
                }
            }
        }
        Ok(())
    }

    /// Lifts each class with a solve along the root set's path, `entries`
    /// each pair's Γ′ and `t.second` its Γ″, into `lifts`.
    #[track_caller]
    fn classes<H, I, N>(
        &self,
        entries: &[EnergyInputs<'_>],
        t: &mut LiftTenants<'_, '_, H, I, N>,
        lifts: &mut [Lift; 8],
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
    {
        let lens = self.lens;
        let rdms: usize = lens.iter().sum();
        let seconds: Vec<EnergyInputs<'_>> = self
            .pairs
            .iter()
            .enumerate()
            .map(|(p, pair)| EnergyInputs {
                dm1: part(&t.second, p * rdms, lens[0]),
                dm2: part(&t.second, p * rdms + lens[0], lens[1]),
                dm3: part(&t.second, p * rdms + lens[0] + lens[1], lens[2]),
                ..*pair
            })
            .collect();
        let path: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> =
            entries.iter().zip(&seconds).collect();
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class == Class::Sijrs || !walked(class, self.counts) {
                continue;
            }
            let (lift, _) = class_uniform_lift(
                self.gpu,
                (class, self.counts),
                (&self.refs, &path),
                self.floor,
                (&mut *t.host, &mut *t.host_info),
                &mut t.work,
                &mut *t.info,
            )
            .map_err(|e| e.with_context(UNIFORM_LIFT_WHO))?;
            lifts[x] = lift;
        }
        Ok(())
    }
}

/// [`pc_effective_hamiltonian_uniform_lifts`]' name in its errors.
const UNIFORM_LIFT_WHO: &str = "nevpt2::pc_effective_hamiltonian_uniform_lifts";
