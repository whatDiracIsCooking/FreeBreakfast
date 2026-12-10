//! Partially contracted NEVPT2 of one state, class by class: the port of
//! the single-state half of `cpp-final:src/nevpt2/energy/pc.cpp`, its
//! README the spec, `docs/nevpt2/nevpt2.tex`'s "The PC energy" the
//! derivation. One class's energy, its cut and its amplitudes are
//! [`class_energy`], over the scratch [`scratch`] sizes; the eight and
//! their total are [`class_energies`], over [`class_energies_scratch`]'s.
//! A state's inputs are SC's [`EnergyInputs`], its classes SC's [`Class`]
//! and its widths SC's [`Batch`]; Sijrs has no active index, so its PC
//! energy is SC's, and [`class_energy`] of it is `sc::class_energy`'s.
//!
//! # The solve
//!
//! Each SC class takes two quadratic forms of a slab row `x_t` (and of
//! its one-body row `h1_t`) over the same matrices, `N_t = x_tᵀ S x_t` and
//! `H_t = x_tᵀ K x_t`; PC keeps the span they contract,
//! `E_t = −c b_tᵀ (K + Δ_t S)⁺ b_t` with `b_t = S x_t + S₁ h1_t`. S, K and
//! S₁ are the same for every tuple, so each class is solved once
//! (`solve_class`): S and K symmetrized, `S = V σ Vᵀ`, the cut,
//! `X = V_kept σ_kept^−½`, `K′ = Xᵀ K X = W λ Wᵀ`, `U = X W`, `T = S U`
//! and `t1 = S₁ᵀ U`. Each slab is then one einsum into that eigenbasis,
//! `y_t = Tᵀ x_t + t1ᵀ h1_t`, read back and finished on the host as
//! `E_t = −c Σ_k y_tk² / (λ_k + Δ_t)`. Every S and K is an
//! [`Intermediate`] SC has, or an RDM, regrouped; none is added, and SC's
//! one-body a17, a19, a23 and a25 are not read: the one-body part enters
//! through S₁ alone.
//!
//! **The cut** drops S's modes at or below `max(1e-13, 100 ε √d, floor)`
//! of its largest eigenvalue, `d` the class's basis size and `floor` the
//! caller's conditioning floor, 0 the round-off cut alone: there is no gap
//! test and no sign test (the C++ README's "The conditioning floor").
//!
//! **Poles, not signs.** For an excited state a perturber may lie below
//! it, so `λ + Δ` may be negative, and the term is as well defined there.
//! A class is a `Numerical` error naming it when S has no positive
//! eigenvalue, or a ket meets a pole: an **intruder**, a mode whose
//! amplitude `|y_tk / (λ_k + Δ_t)|` exceeds 1, or a **denominator at
//! round-off**, `|λ + Δ|` at most `100 ε √d` of the class's largest (the
//! C++ README's "Poles, not signs"). Never a panic.
//!
//! | class | basis, `d` | S | K | S₁ | slabs | `y` | Δ | c |
//! |---|---|---|---|---|---|---|---|---|
//! | Sr | `(p, q, r)`, `n_act³` | `dm3[r,p,q,b,a,c]` | a16 | `dm2[r,p,q,a]` | `[r,a,b,c]` | `ipqr,pqrk->ik`, `ia,ak->ik` | `ε_r` | 1 |
//! | Si | `(p, q, r)`, `n_act³` | `dm3_h[r,p,q,b,a,c]` | a22 | `dm2_h[r,p,q,a]` | `[t,u,i,v]` | `qpir,pqrk->ik`, `ai,ak->ik` | `−ε_i` | 1 |
//! | Sijr | `p`, `n_act` | hdm1 | a3 | | `[r,p,j,i]` | `rpji,pk->rjik` | `ε_r − ε_j − ε_i` | 2 direct − exchange, `(r, i, j)` its partner |
//! | Srsi | `p`, `n_act` | dm1 | k27 | | `[r,s,i,p]`, `[s,r,i,p]` | `rsip,pk->rsik`, the exchange rows `srip,pk->rsik` | `ε_r + ε_s − ε_i` | 2 direct − exchange |
//! | Srs | `(p, q)`, `n_act²` | `rm2[p,q,b,a]` | a7 | | `[r,s,q,p]` | `rsqp,pqk->rsk` | `ε_r + ε_s` | ½ |
//! | Sij | `(p, q)`, `n_act²` | hdm2 | a9 | | `[q,p,i,j]` | `qpij,pqk->ijk` | `−ε_i − ε_j` | ½ |
//! | Sir | `(p, q) ⊕ (p, q)`, `2 n_act²` | the blocks below | the blocks below | `[2 dm1[q,p]; −dm1[q,p]]` | `[r,t,i,u]`, `[r,u,t,i]` | `rpiq,pqk->rik` over T's first block, `rpqi,pqk->rik` its second, `ri,k->rik` | `ε_r − ε_i` | 1 |
//!
//! Sir's basis is its two spin couplings, `(x, p, q)` with `x` the block:
//! `S₁₁ = 2 dm2[q,p,a,b]`, `S₁₂ = S₂₁ = −dm2[q,p,a,b]`,
//! `S₂₂ = 2 δ_pa dm1[q,b] − dm2[q,b,a,p] + δ_ab dm1[q,p]`; `K₁₁ = 2 a12`,
//! `K₁₂ = K₂₁ = −a12`, `K₂₂ = a13`; each block placed by a permute. The
//! C++ wrote them as `"xy,qpab->xpqyab"` over a 2 × 2 coefficient matrix;
//! the elements are the same.
//!
//! Each `y` string is the C++'s, T laid row-major `d × m` so its letters
//! read as the C++'s `t_operand`. Every tuple of a class is walked in
//! order (Sijr and Srsi over every ordered pair, as SC's "2 direct −
//! exchange"), so a class's amplitudes `g_tk = y_tk / (λ_k + Δ_t)` are
//! its tuples in its slab's row-major order, `m` a tuple.
//!
//! **The walk** builds the class's intermediates ([`make`]), the matrices
//! and their solve, then walks its batch axis a [`Batch`] at a time as
//! SC's: each step builds its slabs, contracts them (and its rows of
//! `h1e_v`, Si's columns laid dense first) against T and t1 into `y` and
//! reads `y` back. The finish is elementwise in the tuples, so a batch
//! only reassociates the class's sum. The batch is the caller's width, 0
//! the whole extent, or the widest the scratch and the host end hold
//! (`fb_core_gpu::budget::widest`), as SC's.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `solve_class`, `ClassSolve` at one state | the private `solve_class` |
//! | `pc_sr`, `pc_si`, `pc_sijr`, `pc_srsi`, `pc_srs`, `pc_sij`, `pc_sir` at one state | [`class_energy`] of the class |
//! | `pc_sr_matrices` … `pc_sir_matrices` with `own` | the class's [`make`] and the solve's regrouping |
//! | `pc_intruder_check`, `PcDenominators` | the private poles, checked after the walk |
//! | `pc_class_energies`, `PcClassEnergies` | [`class_energies`], [`ClassEnergies`] |
//! | `pc_class_energies_footprint` | [`class_energies_scratch`] |
//! | `EnergyInputs::pc_floor` | `floor`, an argument |
//! | `PcAmplitudes::Class`' `u` and `g` at one state | [`ClassEnergy::u`], [`ClassEnergy::g`] |
//!
//! **Not here**: the QD walk over pairs of states.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, ExtBlock, MoBlocks, slab};
use super::intermediates::{Intermediate, einsum, einsum_scratch, make};
use super::sc::{self, Batch, Class, EnergyInputs};
use crate::{OP_N, OP_T, RIGHT};

/// The cut's floor, relative to S's largest eigenvalue: the C++'s
/// `kPcTau`.
const TAU: f64 = 1e-13;
/// The cut's multiple of the eigenvalues' round-off `ε √d`, and the
/// denominators' at a pole: the C++'s `kPcNoise`.
const NOISE: f64 = 100.0;

/// One class's PC answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// S's modes the cut drops: `d − m`.
    pub dropped: usize,
    /// The largest dropped eigenvalue of S over its largest, 0 with none
    /// dropped.
    pub cut: f64,
    /// The smallest kept eigenvalue of S over its largest.
    pub kept: f64,
    /// U, the eigenbasis of K over S's kept range, `d × m`
    /// column-major: `K U = S U diag(λ)`, `Uᵀ S U = 1`. Empty for Sijrs.
    pub u: Vec<f64>,
    /// The amplitudes `g_tk = y_tk / (λ_k + Δ_t)`, `m` a tuple, the
    /// tuples in the module's order. Empty for Sijrs.
    pub g: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    fn none() -> ClassEnergy {
        ClassEnergy {
            energy: 0.0,
            dropped: 0,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
            g: Vec::new(),
        }
    }
}

/// The eight classes of one state and their total.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergies {
    /// Each class's, in [`Class::ALL`]'s order.
    pub classes: [ClassEnergy; 8],
    /// `Σ` of the classes' energies: the PC-NEVPT2 correlation energy,
    /// hartree.
    pub total: f64,
}

/// A class's walk: its step and its scratch.
struct Plan {
    /// The batch's width, at most the extent.
    step: usize,
    /// Doubles on gpu0 and pinned.
    device: usize,
    pinned: usize,
}

/// The class's basis size `d` and the extent of its batch axis; Sijrs,
/// SC's, has none.
fn sizes(class: Class, counts: &Counts) -> (usize, usize) {
    let n = counts.act;
    let d = match class {
        Class::Sr | Class::Si => n.pow(3),
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    };
    let first = walked(class)[0].0;
    (d, first.shape(counts)[first.batch_axis()])
}

/// The columns of a class's S₁, `d × n1` row-major: 0 with none.
fn n1(class: Class, n: usize) -> usize {
    match class {
        Class::Sr | Class::Si => n,
        Class::Sir => 1,
        _ => 0,
    }
}

/// The intermediates a class's S, K and S₁ are, or are built from, in
/// order.
fn matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Sr => &[I::A16],
        Class::Si => &[I::A22, I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1, I::A3],
        Class::Srsi => &[I::K27],
        Class::Srs => &[I::Rm2, I::Rm3, I::A7],
        Class::Sij => &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9],
        Class::Sir => &[I::A12, I::A13],
        Class::Sijrs => &[],
    }
}

/// One slab of a class's walk: its block, the C++'s string contracting it
/// with T into `y`, the share of `y` it writes (Srsi's exchange rows the
/// second) and the block of T it reads (Sir's second spin coupling the
/// second).
type Walked = (ExtBlock, &'static str, usize, usize);

/// The slabs a class walks.
fn walked(class: Class) -> &'static [Walked] {
    match class {
        Class::Sr => &[(ExtBlock::Sr, "ipqr,pqrk->ik", 0, 0)],
        Class::Si => &[(ExtBlock::Si, "qpir,pqrk->ik", 0, 0)],
        Class::Sijr => &[(ExtBlock::Sijr, "rpji,pk->rjik", 0, 0)],
        Class::Srsi => &[
            (ExtBlock::Srsi, "rsip,pk->rsik", 0, 0),
            (ExtBlock::SrsiT, "srip,pk->rsik", 1, 0),
        ],
        Class::Srs => &[(ExtBlock::Srs, "rsqp,pqk->rsk", 0, 0)],
        Class::Sij => &[(ExtBlock::Sij, "qpij,pqk->ijk", 0, 0)],
        Class::Sir => &[
            (ExtBlock::Sir1, "rpiq,pqk->rik", 0, 0),
            (ExtBlock::Sir2, "rpqi,pqk->rik", 0, 1),
        ],
        Class::Sijrs => &[(ExtBlock::Sijrs, "", 0, 0)],
    }
}

/// The shares of `y` a class's walk writes.
fn shares(class: Class) -> usize {
    if class == Class::Srsi { 2 } else { 1 }
}

/// The C++'s string contracting a batch's `h1e_v` with t1 into `y`.
fn one_body(class: Class) -> Option<&'static str> {
    match class {
        Class::Sr => Some("ia,ak->ik"),
        Class::Si => Some("ai,ak->ik"),
        Class::Sir => Some("ri,k->rik"),
        _ => None,
    }
}

/// A batch's `h1e_v`'s extents at a batch of `nb`, and the doubles of
/// Si's dense copy of its columns.
fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}

/// A slab's extents over a batch of `nb`.
fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// `y`'s extents at a batch of `nb` and `m` kept modes: the tuples', then
/// `m`.
fn y_dims(class: Class, c: &Counts, nb: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr => [nb, c.core, c.core, m].to_vec(),
        Class::Srsi => [nb, c.virt, c.core, m].to_vec(),
        Class::Srs => [nb, c.virt, m].to_vec(),
        Class::Sij => [nb, c.core, m].to_vec(),
        Class::Sir => [nb, c.core, m].to_vec(),
        _ => [nb, m].to_vec(),
    }
}

/// The tuples of a batch of `nb`.
fn tuples(class: Class, c: &Counts, nb: usize) -> usize {
    y_dims(class, c, nb, 1).iter().product()
}

/// The extents of one block of T, row-major: its active indices, then
/// `m`.
fn t_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr | Class::Srsi => [n, m].to_vec(),
        Class::Sr | Class::Si => [n, n, n, m].to_vec(),
        _ => [n, n, m].to_vec(),
    }
}

/// t1's extents, row-major `n1 × m`: Sir's a vector.
fn t1_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    if class == Class::Sir {
        [m].to_vec()
    } else {
        [n1(class, n), m].to_vec()
    }
}

/// Srs's metric, `S[pq, ab] = rm2[p, q, b, a]`.
const SRS_METRIC: &str = "pqba->pqab";
/// Sr's and Si's metric over their three-index RDM, and S₁ over their
/// two-index one.
const S3_METRIC: &str = "rpqbac->pqrabc";
const S3_ONE_BODY: &str = "rpqa->pqra";
/// Sir's `S₂₂`'s three rows, each its scale, over (δ, dm1), dm2 and
/// (δ, dm1).
const SIR_S22: [(&str, f64); 3] = [
    ("pa,qb->pqab", 2.0),
    ("qbap->pqab", -1.0),
    ("ab,qp->pqab", 1.0),
];

/// The doubles of scratch the regrouping of a class's S, K and S₁ takes
/// beside the solve's matrices.
fn regroup_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Srs => einsum_scratch(SRS_METRIC, &[&all[..4]], &all[..4])?,
        Class::Sr | Class::Si => einsum_scratch(S3_METRIC, &[&all], &all)?.max(einsum_scratch(
            S3_ONE_BODY,
            &[&all[..4]],
            &all[..4],
        )?),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let ops: &[&[usize]] = if spec.contains(',') {
                &[&all[..2], &all[..2]]
            } else {
                &[&all[..4]]
            };
            Ok::<_, Error>(most.max(einsum_scratch(spec, ops, &all[..4])?))
        })?,
        _ => 0,
    })
}

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `batch` ([`Batch::Budget`]'s least, a batch
/// of one), `lwork` syevd's work at every order up to the class's basis
/// size (`n_act³` for Sr and Si, `n_act` for Sijr and Srsi, `n_act²` for
/// Srs and Sij, `2 n_act²` for Sir): `fb_core_gpu::device::syevd_lwork(1..=d, …)`.
/// On gpu0: the class's intermediates, T and t1, then the largest of their
/// builds' scratch, the solve's (S, K, V, X, K X, W and U, `d²` each, three
/// `d` vectors, S₁, and the larger of the work and the regrouping's) and
/// the walk's (its slabs, its `y` and their contraction); pinned, U or the
/// largest `y`. Beside them [`class_energy`] takes one `i32` on gpu0 and
/// one pinned, the eigensolves' flag. Sijrs's is `sc::scratch`'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc::scratch;
/// use fb_mcscf::nevpt2::sc::{self, Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = scratch(Class::Sr, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(scratch(Class::Sr, &counts, Batch::Budget, 64).unwrap().0, one);
/// // Sijrs is SC's.
/// assert_eq!(
///     scratch(Class::Sijrs, &counts, Batch::Width(0), 64).unwrap(),
///     sc::scratch(Class::Sijrs, &counts, Batch::Width(0)).unwrap()
/// );
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc::scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork).map(|p| (p.device, p.pinned))
}

/// The `(device, pinned)` doubles of scratch [`class_energies`] takes
/// over `counts` at `batch`: the most of the eight classes' [`scratch`],
/// since each class takes the one scratch in turn, `lwork` syevd's work
/// at every order up to the largest basis, `max(n_act³, 2 n_act²)`.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc::{class_energies_scratch, scratch};
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_scratch(&counts, Batch::Width(0), 64).unwrap();
/// let sir = scratch(Class::Sir, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sir.0 <= all.0 && sir.1 <= all.1);
/// ```
///
/// # Errors
/// [`scratch`]'s.
pub fn class_energies_scratch(
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = scratch(class, counts, batch, lwork)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

fn plan(class: Class, counts: &Counts, width: usize, lwork: usize) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let work = lwork.max(regroup_scratch(class, n)?);
    let solve = 7 * d * d + 3 * d + d * n1 + work;
    let y = shares(class) * tuples(class, counts, step) * d;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, d);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: made + d * d + d * n1 + build.max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// The widest batch whose [`plan`] fits `room`, `(device, pinned)`
/// doubles (SC's "The batch").
fn fit(class: Class, counts: &Counts, lwork: usize, room: (usize, usize)) -> Result<usize> {
    let extent = sizes(class, counts).1;
    let widths: Vec<usize> = (1..=extent.max(1)).collect();
    let bytes = |d: usize| d.saturating_mul(size_of::<f64>());
    let room_bytes = (bytes(room.0) as u64, bytes(room.1) as u64);
    let fits = widest(&widths, room_bytes, |w| {
        plan(class, counts, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
            (bytes(p.device), bytes(p.pinned))
        })
    });
    fits.ok_or_else(|| {
        let least = plan(class, counts, 1, lwork).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 PC {class:?}: a batch of one row takes {} doubles of scratch and {} of its \
             host end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}

/// `class`'s PC energy, cut and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, its slabs `batch` of its batch axis at a
/// time, each read back through the host end `host` (the module's "The
/// walk"), S cut at `max(1e-13, 100 ε √d, floor)` of its largest
/// eigenvalue (the module's "The cut"; 0 the round-off cut alone).
/// `scratch` and `host` hold [`scratch`]'s doubles at syevd's work over
/// the class's orders, which this queries on `gpu`; `info` and `host_info`
/// one `i32` each, the eigensolves' flag. It synchronizes twice for the
/// solve and once a slab. Sijrs is `sc::class_energy`'s, its energy alone.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; `Numerical` naming the class for a failed eigensolve, a
/// metric with no positive eigenvalue, an intruder or a denominator at
/// round-off (the module's "Poles, not signs"); an intermediate's, a
/// slab's, a contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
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
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[allow(
    clippy::too_many_arguments,
    reason = "the blocks, the state, the floor and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        let of_sc = sc::class_energy(gpu, class, counts, blocks, inputs, batch, host, scratch)?;
        return Ok(ClassEnergy {
            energy: of_sc.energy,
            ..ClassEnergy::none()
        });
    }
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok(ClassEnergy::none());
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, lwork, (scratch.len(), host_len))?,
    };
    let plan = plan(class, counts, width, lwork)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: its scratch is {} doubles and its host end {}, under the {} and \
             {} it takes",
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
        host_info,
    };
    walk.class(class, blocks, plan.step, floor, scratch, info)
}

/// The eight classes of the state `inputs`, in [`Class::ALL`]'s order,
/// and their total: [`class_energy`] of each in turn at `floor` over the
/// one `scratch` and `host`, which hold [`class_energies_scratch`]'s
/// doubles. A refused class is the call's error: a total without it is
/// not PC-NEVPT2.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy's but the class")]
#[track_caller]
pub fn class_energies<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergies>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            class_energy(
                gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
            )
        })
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// A class's solve, on the host: λ, the cut, and U.
struct Solved {
    /// K′'s eigenvalues, ascending, `m` of them.
    lambda: Vec<f64>,
    dropped: usize,
    cut: f64,
    kept: f64,
    /// U, `d × m` column-major.
    u: Vec<f64>,
}

/// A class's denominators `λ_k + Δ_t` over its walk, the C++'s
/// `PcDenominators`: the one nearest zero and the largest amplitude, each
/// `(λ + Δ, g)`, and the largest `|λ + Δ|`.
struct Poles {
    nearest: (f64, f64),
    strongest: (f64, f64),
    largest: f64,
}

impl Poles {
    fn new() -> Poles {
        Poles {
            nearest: (f64::INFINITY, 0.0),
            strongest: (0.0, 0.0),
            largest: 0.0,
        }
    }

    /// One mode of one tuple: its denominator and its amplitude, a NaN
    /// taken as the nearest and the strongest, so it is refused.
    fn add(&mut self, den: f64, g: f64) {
        if den.is_nan() || den.abs() < self.nearest.0.abs() {
            self.nearest = (den, g);
        }
        if g.is_nan() || g.abs() > self.strongest.1.abs() {
            self.strongest = (den, g);
        }
        self.largest = self.largest.max(den.abs());
    }

    /// The C++'s `pc_intruder_check` over a basis of `d`: a denominator at
    /// round-off, at most `100 ε √d` of the largest, or an amplitude past
    /// 1 in magnitude, is `Numerical` naming the class.
    fn check(&self, class: Class, d: usize) -> Status {
        let floor = NOISE * f64::EPSILON * (d as f64).sqrt() * self.largest;
        let (den, g) = self.nearest;
        if den.is_nan() || den.abs() <= floor {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: a denominator λ + Δ = {den:.3e} is at round-off (at most \
                 {floor:.3e}, 100 ε √d of its largest), amplitude {g:.3e}"
            )));
        }
        let (den, g) = self.strongest;
        if g.is_nan() || g.abs() > 1.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: an intruder, amplitude y / (λ + Δ) = {g:.3e} at λ + Δ = \
                 {den:.3e}, beyond 1"
            )));
        }
        Ok(())
    }
}

/// What every step of a walk reads.
struct Walk<'w, 'a, H, I> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    inputs: &'w EnergyInputs<'a>,
    host: &'w mut Option<H>,
    host_info: &'w mut Option<I>,
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `f` of `src` read back through the host end.
    #[track_caller]
    fn read<R>(&mut self, src: &impl DeviceSlice<f64>, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let end = crate::home(self.host, "nevpt2 PC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// An eigensolve's values `src` read back with its flag `info`, a
    /// failed one `Numerical` naming the class and `what` it solved.
    #[track_caller]
    fn eigen(
        &mut self,
        class: Class,
        what: &str,
        src: &impl DeviceSlice<f64>,
        info: &impl DeviceSlice<i32>,
    ) -> Result<Vec<f64>> {
        let end = crate::home(self.host, "nevpt2 PC's");
        let flag = crate::home(self.host_info, "nevpt2 PC's flag");
        let on = self.gpu.stream();
        let read = on
            .download(end, src)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..src.len()].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its {what} returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = crate::home(self.host, "nevpt2 PC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// The class: its intermediates, its solve, then its walk and its
    /// poles.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &MoBlocks<impl DeviceSlice<f64>>,
        step: usize,
        floor: f64,
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc) = (counts.act, counts.core);
        let (d, extent) = sizes(class, counts);
        let n1 = n1(class, n);
        let inputs = *self.inputs;
        let built = matrices(class);
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut t1, mut region) = split_at_mut(&mut rest, d * n1);

        // The intermediates, each after those it reads.
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(&mut made, at);
            let mut offset = 0;
            let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
                .iter()
                .zip(&lens)
                .map(|(&b, &len)| {
                    offset += len;
                    (b, part(&done, offset - len, len))
                })
                .collect();
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut region)?;
            at += lens[k];
        }
        let made = part(&made, 0, made_len);
        let get = |which: Intermediate| -> Part<'_, f64> {
            let at: usize = built
                .iter()
                .zip(&lens)
                .take_while(|(b, _)| **b != which)
                .map(|(_, len)| len)
                .sum();
            part(&made, at, which.len(n))
        };
        let solved =
            self.solve_class(class, &get, d, floor, (&mut t, &mut t1), &mut region, info)?;
        let m = solved.lambda.len();

        // The walk.
        let td = t_dims(class, n, m);
        let t_block = |b: usize| part(&t, b * (d / 2) * m, td.iter().product());
        let t1d = t1_dims(class, n, m);
        let t1p = part(&t1, 0, n1 * m);
        let mut energy = 0.0;
        let mut g = Vec::new();
        let mut poles = Poles::new();
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let count = tuples(class, counts, nb) * m;
            let out = y_dims(class, counts, nb, m);
            let (mut y, mut rest) = split_at_mut(&mut region, shares(class) * count);
            gpu.stream().zero(&mut y)?;
            for &(block, spec, share, tb) in walked(class) {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product();
                let (mut x, mut work) = split_at_mut(&mut rest, len);
                slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                let ops = [(part(&x, 0, len), &dims[..]), (t_block(tb), &td[..])];
                let mut ys = part_mut(&mut y, share * count, count);
                einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            }
            if let Some(spec) = one_body(class) {
                let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
                let (mut h1e_copy, mut work) = split_at_mut(&mut rest, copy);
                // The batch's h1e_v: Si's columns laid dense, the others'
                // rows.
                let h1e_v = match class {
                    Class::Si => {
                        let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                        let to = Block::whole(&[n, nb]);
                        permute(
                            gpu,
                            1.0,
                            (&inputs.h1e_v_si, &from),
                            0.0,
                            (&mut h1e_copy, &to),
                        )?;
                        part(&h1e_copy, 0, copy)
                    }
                    Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                    _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
                };
                let ops = [(h1e_v, &h1e_dims[..]), (t1p, &t1d[..])];
                let mut ys = part_mut(&mut y, 0, count);
                einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            }
            let inputs = self.inputs;
            let lambda = &solved.lambda;
            self.read(&part(&y, 0, shares(class) * count), |y| {
                finish(
                    counts,
                    inputs,
                    class,
                    (b0, b1),
                    y,
                    lambda,
                    &mut energy,
                    &mut g,
                    &mut poles,
                );
            })?;
            b0 = b1;
        }
        poles.check(class, d)?;
        Ok(ClassEnergy {
            energy,
            dropped: solved.dropped,
            cut: solved.cut,
            kept: solved.kept,
            u: solved.u,
            g,
        })
    }

    /// The C++'s `solve_class` (the module's "The solve"): the class's S,
    /// K and S₁ from its intermediates `get` and the inputs (the module's
    /// table), S cut at `floor` and the rest, into T, row-major `d × m`,
    /// and t1, row-major `n1 × m`; `region` the rest of the scratch. It
    /// reads σ, λ and U back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its matrices, its floor and its tenants"
    )]
    #[track_caller]
    fn solve_class<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        d: usize,
        floor: f64,
        (t, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        use Intermediate as I;
        let gpu = self.gpu;
        let n = self.counts.act;
        let n1 = n1(class, n);
        let inputs = *self.inputs;
        let dispatch = |x: usize| {
            i32::try_from(x).map_err(|_| {
                Error::config(format!(
                    "nevpt2 PC {class:?}: a basis of {x} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let di = dispatch(d)?;
        let d2 = d * d;
        let (mut s_sym, mut rest) = split_at_mut(region, d2);
        let (mut k_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (mut v, mut rest) = split_at_mut(&mut rest, d2);
        let (mut x, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kx, mut rest) = split_at_mut(&mut rest, d2);
        let (mut w, mut rest) = split_at_mut(&mut rest, d2);
        let (mut u, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, d);
        let (mut lambda, mut rest) = split_at_mut(&mut rest, d);
        let (mut inv, mut rest) = split_at_mut(&mut rest, d);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);

        // S and K row-major d × d, regrouped into v and w where they are
        // not an intermediate or an RDM as they lie; S₁ into s1.
        let all = [n; 6];
        let (s, k) = match class {
            Class::Sijr => (get(I::Hdm1), get(I::A3)),
            Class::Srsi => (inputs.dm1, get(I::K27)),
            Class::Sij => (get(I::Hdm2), get(I::A9)),
            Class::Srs => {
                gpu.stream().zero(&mut v)?;
                let ops = [(get(I::Rm2), &all[..4])];
                einsum(
                    gpu,
                    SRS_METRIC,
                    &ops,
                    None,
                    1.0,
                    (&mut v, &all[..4]),
                    &mut work,
                )?;
                (part(&v, 0, d2), get(I::A7))
            }
            Class::Sr | Class::Si => {
                let (dm3, dm2, k) = if class == Class::Sr {
                    (inputs.dm3, inputs.dm2, get(I::A16))
                } else {
                    (get(I::Dm3H), get(I::Dm2H), get(I::A22))
                };
                gpu.stream().zero(&mut v)?;
                gpu.stream().zero(&mut s1)?;
                let ops = [(dm3, &all[..])];
                einsum(gpu, S3_METRIC, &ops, None, 1.0, (&mut v, &all), &mut work)?;
                let ops = [(dm2, &all[..4])];
                einsum(
                    gpu,
                    S3_ONE_BODY,
                    &ops,
                    None,
                    1.0,
                    (&mut s1, &all[..4]),
                    &mut work,
                )?;
                (part(&v, 0, d2), k)
            }
            _ => {
                let (a12, a13) = (get(I::A12), get(I::A13));
                self.sir((&mut v, &mut w, &mut s1), (a12, a13), &mut x, &mut work)?;
                (part(&v, 0, d2), part(&w, 0, d2))
            }
        };

        // S and K symmetrized: ½ (A + Aᵀ), which row-major is its
        // column-major self.
        gpu.geam(OP_N, OP_T, di, di, 0.5, &s, di, 0.5, &s, di, &mut s_sym, di)?;
        gpu.geam(OP_N, OP_T, di, di, 0.5, &k, di, 0.5, &k, di, &mut k_sym, di)?;

        // S = V diag(σ) Vᵀ, σ ascending, so the dropped modes are a prefix.
        gpu.stream().copy_device(&mut v, &s_sym)?;
        self.eigensolve(class, d, &mut v, &mut sigma, &mut work, info)?;
        let sigma = self.eigen(class, "metric", &sigma, info)?;
        let s_max = sigma[d - 1];
        if s_max.is_nan() || s_max <= 0.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is \
                 {s_max:e})"
            )));
        }
        let round_off = f64::EPSILON * (d as f64).sqrt();
        let cut = TAU.max(NOISE * round_off).max(floor) * s_max;
        let dropped = sigma.iter().take_while(|&&e| e <= cut).count();
        let m = d - dropped;
        if m == 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its cut at {cut:e} drops every mode of its metric"
            )));
        }
        let mi = dispatch(m)?;

        // X = V_kept diag(σ_kept^−½), d × m column-major: V's last m
        // columns.
        let kept = &sigma[dropped..];
        let mut inv = part_mut(&mut inv, 0, m);
        self.put(&mut inv, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&v, dropped * d, d * m);
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv, &mut x, di)?;

        // K′ = Xᵀ K X, m × m, then K′ = W diag(λ) Wᵀ in place.
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_sym, di, &x, di, 0.0, &mut kx, di,
        )?;
        let mut w = part_mut(&mut w, 0, m * m);
        gpu.gemm(
            OP_T, OP_N, mi, mi, di, 1.0, &x, di, &kx, di, 0.0, &mut w, mi,
        )?;
        let mut lambda = part_mut(&mut lambda, 0, m);
        self.eigensolve(class, m, &mut w, &mut lambda, &mut work, info)?;

        // U = X W, d × m column-major; T = S U, laid row-major d × m: the
        // column-major m × d Uᵀ S; t1 = S₁ᵀ U, laid row-major n1 × m: the
        // column-major m × n1 Uᵀ S₁, S₁ row-major d × n1 the column-major
        // n1 × d S₁ᵀ.
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &x, di, &w, mi, 0.0, &mut u, di)?;
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s_sym, di, 0.0, t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(n1)?;
            gpu.gemm(OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, t1, mi)?;
        }
        let lambda = self.eigen(class, "Dyall block over the kept metric", &lambda, info)?;
        let u = self.read(&part(&u, 0, d * m), <[f64]>::to_vec)?;
        Ok(Solved {
            lambda,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / s_max
            } else {
                0.0
            },
            kept: sigma[dropped] / s_max,
            u,
        })
    }

    /// Sir's S, K and S₁ (the module's "Sir's basis"), row-major, into
    /// `s`, `k` and `s1`, its `S₂₂` built in `tmp` first, the einsums'
    /// scratch `work`.
    #[track_caller]
    fn sir(
        &self,
        (s, k, s1): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (a12, a13): (Part<'_, f64>, Part<'_, f64>),
        tmp: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let inputs = self.inputs;
        let n = self.counts.act;
        let n2 = n * n;
        let all = [n; 4];
        // Block (x, y) of a d × d matrix, rows x n² on, columns y n² on;
        // and the same block with its row index split (p, q).
        let square =
            |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
        let split =
            |x: usize, y: usize| Block::of(&[2 * n, n, 2 * n2], &[x * n, 0, y * n2], &[n, n, n2]);
        let whole = Block::whole(&[n2, n2]);
        // S₁₁, S₁₂ and S₂₁: dm2[q,p,a,b], read (p, q, ab).
        let dm2_qp = Block::whole(&[n, n, n2]).permuted(&[1, 0, 2]);
        for (x, y, alpha) in [(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0)] {
            permute(gpu, alpha, (&inputs.dm2, &dm2_qp), 0.0, (s, &split(x, y)))?;
        }
        // S₂₂.
        let mut s22 = part_mut(tmp, 0, n2 * n2);
        gpu.stream().zero(&mut s22)?;
        for (spec, alpha) in SIR_S22 {
            let two = [(inputs.delta, &all[..2]), (inputs.dm1, &all[..2])];
            let one = [(inputs.dm2, &all[..])];
            let ops: &[(Part<'_, f64>, &[usize])] = if spec.contains(',') { &two } else { &one };
            einsum(gpu, spec, ops, None, alpha, (&mut s22, &all), work)?;
        }
        permute(gpu, 1.0, (&s22, &whole), 0.0, (s, &square(1, 1)))?;
        // K: a12's blocks and a13.
        for (x, y, alpha, from) in [
            (0, 0, 2.0, a12),
            (0, 1, -1.0, a12),
            (1, 0, -1.0, a12),
            (1, 1, 1.0, a13),
        ] {
            permute(gpu, alpha, (&from, &whole), 0.0, (k, &square(x, y)))?;
        }
        // S₁ = [2 dm1[q,p]; −dm1[q,p]], d × 1.
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let to = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(gpu, alpha, (&inputs.dm1, &dm1_t), 0.0, (s1, &to))?;
        }
        Ok(())
    }

    /// `a = V diag(w) Vᵀ` in place at order `order`, its work checked
    /// against the solver's query first.
    #[track_caller]
    fn eigensolve(
        &self,
        class: Class,
        order: usize,
        a: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let need = self.gpu.syevd_lwork(order)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {order} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        self.gpu.syevd(order, a, w, work, info)
    }
}

/// One read's share of a class: its `y` rows (Srsi's exchange rows after
/// them), each tuple's Δ over the batch `[b0, b1)`, the class's sum
/// `−c Σ_k y_tk² / (λ_k + Δ_t)` (Sijr's and Srsi's `2 y_t² − y_t y_t′`)
/// added into `energy`, each amplitude appended to `g` and each mode
/// added to `poles`.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
fn finish(
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: &mut Vec<f64>,
    poles: &mut Poles,
) {
    let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
    let (ec, ev) = (inputs.e_core, inputs.e_virt);
    let row = |t: usize| &y[t * m..(t + 1) * m];
    let mut add = |own: &[f64], partner: Option<&[f64]>, c: f64, delta: f64| {
        for (k, (&yk, &l)) in own.iter().zip(lambda).enumerate() {
            let den = l + delta;
            *energy -= match partner {
                Some(p) => (2.0 * yk * yk - yk * p[k]) / den,
                None => c * yk * yk / den,
            };
            g.push(yk / den);
            poles.add(den, yk / den);
        }
    };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let partner = Some(row(at(r, i, j)));
                        add(row(at(r, j, i)), partner, 1.0, e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let exchange = (b1 - b0) * nv * nc;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        add(row(t), Some(row(exchange + t)), 1.0, e_r + e_s - e_i);
                    }
                }
            }
        }
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    add(row(r * nv + s), None, 0.5, e_r + e_s);
                }
            }
        }
        Class::Sij => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    add(row(i * nc + j), None, 0.5, -(e_i + e_j));
                }
            }
        }
        Class::Sr => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                add(row(r), None, 1.0, e_r);
            }
        }
        Class::Si => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                add(row(i), None, 1.0, -e_i);
            }
        }
        Class::Sir => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    add(row(r * nc + i), None, 1.0, e_r - e_i);
                }
            }
        }
        Class::Sijrs => {}
    }
}
