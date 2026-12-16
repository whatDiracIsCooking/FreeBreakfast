//! The NEVPT2 Hessian's parameter response and total tangent t_x, of one
//! root and over a state average (`docs/nevpt2_hessian.md`, "The parameter
//! response and the tangent"; `nevpt2.tex` eqs. `koo` and `tx`): the port of
//! `cpp-final:src/hessian/df_nevpt2_tangents.cpp` and its README's "The
//! NEVPT2 parameter response and total tangent". Per run of coordinates,
//! from [`crate::derivative::Tenants::integrals`]' (h^x, τ^x, W^x) and the
//! CP-CASSCF columns λ^x the caller solved, [`tangents`] writes
//!
//! ```text
//! ḣ^x = h^x + O(h, τ^x + κ^x)      Ḃ^x_Q = W^x_Q + O(B_Q, τ^x + κ^x)      ċ^x = c^x
//! κ^x = κ^x_nr + κ^x_oo            κ^x_oo,pq = −f^(x)_pq / (ε_p − ε_q)
//! ```
//!
//! O(M, t) = tᵀ M + M t the one-index transform, τ^x = −½ S^x the Löwdin
//! connection the derivative integrals leave to their consumer, (p, q)
//! core–core or virtual–virtual, in the MO basis of C.
//!
//! # The response, in order
//!
//! 1. **κ_nr and c^x** are λ^x: z_o unpacked by [`Pairs::unpack`] (C → C
//!    exp κ), z_c the CI response itself, the caller's columns. A Hessian
//!    that has solved them does not solve them again.
//! 2. **f^(x)**, the first-order change of f's inactive blocks along
//!    everything but κ_oo: [`builders_tangent`]'s f blocks along
//!    (h^x + O(h, τ + κ_nr), W^x + O(B, τ + κ_nr), c^x), ε the diagonals of
//!    its value's.
//! 3. **κ_oo** by [`kappa_oo`], one division a pair, then its own
//!    transform onto ḣ and Ḃ, and κ the sum. Along κ_oo f_pq moves by
//!    κ_pq (ε_p − ε_q) and nothing else f reads moves (a core–core or
//!    virtual–virtual rotation leaves D and γ), so f's off-diagonal
//!    inactive blocks stay zero to first order along t_x.
//!
//! Each one-index transform is gemms over the MO factor: O(h, t) two; on
//! B, `B_Q t` for every Q is one gemm over B as the `(n_aux n_mo) × n_mo`
//! matrix of rows (Q, p), and `tᵀ B_Q` one strided-batched gemm over its
//! `n_aux × n_mo` slabs. Every B_Q is symmetric, so the sum is too and
//! either orbital index may lead: W^x's `(Q, p, q)` at
//! `Q + n_aux (p + n_mo q)` is B_MO's `[p][q][Q]` as it stands, with no
//! transpose.
//!
//! # The degenerate-pair rule
//!
//! z^c's ([`super::zc`]) at its constants: under a gap of 1e-6 Eh κ_oo is
//! 0 while |f^(x)_pq| is at most 1e-8, a split the displacement does not
//! lift. Past that **SC refuses**, `Numerical`, naming the pair, the gap,
//! f^(x)_pq and the coordinate: SC is not invariant to the rotation, and
//! κ_oo enters its Hessian quadratically. **PC records** every pair under
//! the floor along every coordinate as a [`Degenerate`], κ_oo left 0, and
//! goes on: PC is invariant to the rotation and takes the pair's
//! off-diagonal f in the Hessian itself ("A degenerate inactive pair").
//! PC's reach is wider than the floor: [`taken_pairs`] takes every pair
//! closer than [`REACH`], 1e-4 Eh, and every pair of a cluster such pairs
//! chain together, up to [`CLUSTER`] orbitals; a larger cluster falls back
//! to disjoint pairs under the reach, the closest first, its other pairs
//! divided. A pair under the floor is recorded whatever the fallback
//! leaves, so a cluster past [`CLUSTER`] that pairs under the floor still
//! join is the Hessian's refusal. An off-diagonal |f_pq| above 1e-8 at
//! the point is refused, `Numerical`: the orbitals are not canonical, and
//! the division is f_pq = 0's stationarity only where f is diagonal.
//!
//! # Over a state average
//!
//! [`qd_tangents`] is the QD-NEVPT2 Hessian's (`docs/nevpt2_hessian.md`,
//! "The parameter response and the tangent", its state average; the port
//! of `cpp-final:src/hessian/df_qd_nevpt2_tangents.cpp`): the inputs
//! of H^eff, (h_MO, B_MO, {c_r}), along
//!
//! ```text
//! ḣ^x = h^x + O(h, τ^x + κ^x)      Ḃ^x_Q = W^x_Q + O(B_Q, τ^x + κ^x)
//! ċ^x_r = ξ^x_r + Σ_s θ^x_sr c_s   θ_rs = −θ_sr      κ^x = κ^x_nr + κ^x_oo
//! ```
//!
//! in three block-triangular steps, each closed once the one before it is:
//!
//! 1. **CP-SA-CASSCF**, the caller's columns, one solve for every QD
//!    state: z_o unpacks to κ_nr, z_c is the ξ_r (off every root), and Θ
//!    the rotations of the pairs of **unequal** weights
//!    ([`rotating_pairs`]), which E_SA sees. Weights equal for some pairs
//!    only (0.4, 0.4, 0.2) are taken: each pair rotates in the solve or is
//!    step 2's.
//! 2. **The equal-weight rotations**, Eq. `qd-theta` by [`theta`]:
//!    θ^x_sr = 𝓗^x_sr / (E_r − E_s), 𝓗^x_sr = Σ ḣ1e_tu γ^(sr)_tu +
//!    ½ Σ (tu|vw)˙ Γ^(sr)_tuvw the change of ⟨c_s|H|c_r⟩ along step 1, the
//!    active Hamiltonian's tangent from [`qd_builders_tangent`]'s `h1e` and
//!    `eri` against the roots' transition RDMs (`fb_ci::rdm::trans_rdm12`,
//!    symmetrized, as a real H reads them). ξ adds nothing
//!    (⟨ξ_s|H|c_r⟩ = E_r ⟨ξ_s|c_r⟩ = 0 at eigenvectors), and nor does κ_oo
//!    (a core–core or virtual–virtual rotation leaves h1e and (tu|vw)).
//! 3. **κ_oo at f^SA**: [`kappa_oo`] over [`qd_builders_tangent`]'s f^SA
//!    blocks along steps 1 and the unequal Θ, ε f^SA's diagonal. γ̇_SA
//!    takes a rotation by (w_r − w_s), so an equal-weight θ moves f^SA not
//!    at all, and the tangent taken before step 2's θ is added serves both.
//!
//! A rotation of the roots is one gemm a coordinate over them, ċ += C T
//! with T the `n × n` antisymmetric matrix of the coordinate's θ. Every
//! rotation, the solve's and Eq. `qd-theta`'s, is returned for the L_xx
//! actions ([`QdResponse::theta`]) with max |θ| and κ_oo's [`Response`].
//!
//! **Near a degeneracy it refuses**, `Numerical`: two roots under 1e-8 Eh
//! apart before anything runs, naming both; a rotation |θ^x_sr| above 10
//! per bohr, the solve's or Eq. `qd-theta`'s, naming the pair and the
//! coordinate, `root_rotation`'s bound, where the quadratic model holds
//! within about 1/20 bohr. The QD gap is not this call's: H^eff's
//! eigenvectors are the Hessian's. At one root of weight 1 there is no
//! pair, f^SA is f, and [`qd_tangents`] is [`tangents`].
//!
//! **All-electron**: the Hessian refuses a frozen core
//! (`docs/nevpt2_hessian.md`, "The decisions"), and so do the builders'
//! tangent and this.
//!
//! # Dynamic weights
//!
//! With `[casscf] dynamic_weights_beta` the weights move with the roots'
//! energies, and t_x gains a weight slot (`docs/nevpt2_hessian.md`,
//! "Dynamic weights": the responses): [`weight_tangents`]'
//! ẇ^x = W′ dE/dx, from the roots' total first derivatives the
//! dynamically weighted CASSCF Hessian forms, which the builders' tangent
//! takes as γ̇_SA += Σ_r ẇ^x_r γ_r and the QD product answers with p's
//! tangent. It refuses a converged weight under [`WEIGHT_FLOOR`], naming β.
//! This is new: the C++ tree had no dynamically weighted NEVPT2 Hessian.
//!
//! | C++ (`free_breakfast::hessian`) | Here |
//! |---|---|
//! | `df_nevpt2_tangents` over `df_integral_derivatives`' chunks | [`tangents`], one run of coordinates into the caller's stacks, which it consumes before the next |
//! | the `consume` callback | the caller's `(h_dot, b_dot, kappa)`, read after the call |
//! | the κ_oo loop, `kTangentGapFloor`, `kTangentZeroSource`, `kTangentCanonicalTolerance` | [`kappa_oo`], over [`super::zc`]'s `GAP_FLOOR` and `ZERO_SOURCE` and the module's canonical tolerance |
//! | `DegeneratePair` | [`Degenerate`] |
//! | `pc_taken_pairs`, `kPcPairReach`, `kPcClusterLimit` | [`taken_pairs`], [`REACH`], [`CLUSTER`] |
//! | h_MO and B_MO from AO h and B inside the call | the caller's, the point [`builders_tangent`] takes |
//! | W^x transposed to B's layout by a `geam` | none: the derivative's W^x is in B_MO's layout |
//! | `nevpt2_tangent_chunk_footprint`, `widest_fitting` | [`tangents_scratch`] at the caller's run |
//! | `df_qd_nevpt2_tangents` | [`qd_tangents`], over [`qd_tangents_scratch`]'s, one run of coordinates into the caller's four stacks |
//! | its `rotate` by two axpys a pair | one gemm a coordinate by the rotation matrix |
//! | Eq. qd-theta's loop and `kSaCasscfMaxRotation` | [`theta`], over `root_rotation`'s 10 per bohr |
//! | `QdNevpt2Tangents` | [`QdResponse`] |
//! | `state_averaged_electrons`' root-gap check | the root-gap floor, `root_rotation`'s 1e-8 Eh, first |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use super::adjoint::{Field, Functional, read};
use super::tangent::{builders_tangent, qd_builders_tangent, qd_outputs_len};
use super::zc::{GAP_FLOOR, ZERO_SOURCE};
use crate::dynamic_weights::DynamicWeights;
use crate::orbital_pairs::Pairs;
use crate::root_rotation::{GAP_FLOOR as ROOT_GAP_FLOOR, MAX_ROTATION};
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T};

/// The largest off-diagonal |f_pq| over the core or the virtuals of
/// orbitals still canonical; a canonicalized CASSCF's sits at round-off.
const CANONICAL: f64 = 1e-8;

/// PC's reach, Eh: a core or virtual pair closer than this is left
/// unrotated and taken by its off-diagonal f, never divided
/// (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"; `cpp-final`'s
/// `kPcPairReach`, #1296). It sits between the two errors a pair can
/// carry: the division's rounding, C / gap² left by its cancelling 1/gap²
/// parts, past it at most 3e-11 Eh/bohr² on `nh3_near_631g`'s family and
/// about 6e-9 at the Cope study's C, 200 times that one's; and the pair's
/// terms' O(gap) bias, under it at most 5e-5 of their part, under 0.1 of
/// a bar there.
pub const REACH: f64 = 1e-4;

/// The most orbitals one cluster of pairs under [`REACH`] is taken whole
/// with (`docs/nevpt2_hessian.md`, "A degenerate inactive pair";
/// `cpp-final`'s `kPcClusterLimit`, #1314): its m (m − 1) / 2 pairs take
/// three products each and every two sharing an orbital one more, about
/// m⁴ / 4, some 120 at six.
pub const CLUSTER: usize = 6;

/// The pairs `[p, q]`, q < p, indices into `eps`, one inactive block's
/// orbital energies (the core's or the virtuals'), that PC's rule takes by
/// their off-diagonal f, the closest first (the module's "The
/// degenerate-pair rule"): every pair within a cluster, a run of orbitals
/// that pairs closer than [`REACH`] chain together, those past the reach
/// between its ends among them; within a cluster of more than [`CLUSTER`]
/// orbitals only the pairs under the reach, each orbital in one at most.
/// `cpp-final`'s `pc_taken_pairs`.
///
/// ```
/// use fb_mcscf::nevpt2::hessian_tangents::taken_pairs;
///
/// // 0, 1 and 2 a step of 2⁻¹⁴ Eh (6.1e-5) apart: one cluster, its ends'
/// // 1.2e-4 taken too; 3 alone.
/// let h = 2.0_f64.powi(-14);
/// assert_eq!(taken_pairs(&[0.0, h, 2.0 * h, 1.0]), [[1, 0], [2, 1], [2, 0]]);
/// // Seven in a chain: past six, disjoint pairs under the reach.
/// let chain: Vec<f64> = (0..7).map(|o| f64::from(o) * h).collect();
/// assert_eq!(taken_pairs(&chain), [[1, 0], [3, 2], [5, 4]]);
/// ```
#[must_use]
pub fn taken_pairs(eps: &[f64]) -> Vec<[usize; 2]> {
    // The clusters are runs of the sorted energies whose steps are under
    // the reach: in one dimension, the components of the pairs under it.
    let mut order: Vec<usize> = (0..eps.len()).collect();
    order.sort_by(|&a, &b| eps[a].total_cmp(&eps[b]));
    let mut close: Vec<(f64, usize, usize)> = Vec::new();
    #[allow(
        clippy::disallowed_macros,
        reason = "two flags an orbital of one block"
    )]
    let (mut past, mut used) = (vec![false; eps.len()], vec![false; eps.len()]);
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && eps[order[end]] - eps[order[end - 1]] < REACH {
            end += 1;
        }
        let run = &order[start..end];
        for (at, &a) in run.iter().enumerate() {
            past[a] = run.len() > CLUSTER;
            for &b in &run[..at] {
                let gap = (eps[a] - eps[b]).abs();
                if !past[a] || gap < REACH {
                    close.push((gap, a.max(b), a.min(b)));
                }
            }
        }
        start = end;
    }
    close.sort_by(|a, b| (a.0.total_cmp(&b.0)).then((a.1, a.2).cmp(&(b.1, b.2))));
    // Past the bound, each orbital in one pair at most, the closest first.
    let mut taken = Vec::new();
    for (_, p, q) in close {
        if past[p] {
            if used[p] || used[q] {
                continue;
            }
            (used[p], used[q]) = (true, true);
        }
        taken.push([p, q]);
    }
    taken
}

/// A near-degenerate inactive pair PC took along one coordinate, its κ_oo
/// left 0 (the module's "The degenerate-pair rule").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Degenerate {
    /// The coordinate, `3 A + k`.
    pub coordinate: usize,
    /// The pair's upper orbital, both core or both virtual, over every
    /// orbital.
    pub p: usize,
    /// Its lower orbital, q < p.
    pub q: usize,
    /// ε_p − ε_q, Eh.
    pub gap: f64,
    /// f^(x)_pq, symmetrized.
    pub f: f64,
    /// The change of the pair's split, (f^(x)_pp − f^(x)_qq) / 2.
    pub split: f64,
}

/// What [`tangents`] reports beside the stacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Response {
    /// PC's taken pairs, [`taken_pairs`]' and those under the floor,
    /// coordinate by coordinate; empty for SC, which refuses the floor's.
    pub degenerate: Vec<Degenerate>,
    /// The largest |κ_oo| written over the run.
    pub max_kappa_oo: f64,
}

/// κ_oo along one coordinate into `kappa` (`n_mo²`, column-major, κ_pq at
/// `p + n_mo q`, antisymmetric), every element but the core–core and
/// virtual–virtual pairs' left as it is: `value` is f's two inactive
/// blocks at the point and `tangent` their change f^(x) along everything
/// but κ_oo, each `(f_core, f_virt)` row-major as
/// [`super::tangent::Outputs`] lays them out; `coordinate` names the
/// coordinate, and `pc` takes PC's rule (the module's "The degenerate-pair
/// rule"), recording its pairs, [`taken_pairs`]' of each block and those
/// under the floor, onto `pairs`, their κ_oo left 0. Returns the largest
/// |κ_oo| written.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian_tangents::kappa_oo;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// // Two core orbitals, one active, none virtual: f_core is 2 × 2.
/// let f = Functional { counts: Counts { aux: 1, core: 2, act: 1, virt: 0 }, frozen: 0, electrons: 2 };
/// let value = [-1.0, 0.0, 0.0, -0.5];
/// let tangent = [0.0, 0.2, 0.2, 0.0];
/// let mut kappa = [0.0; 9];
/// let mut pairs = Vec::new();
/// let most = kappa_oo(&f, (&value, &[]), (&tangent, &[]), (0, false), &mut kappa, &mut pairs).unwrap();
/// assert_eq!(kappa[1], -0.2 / 0.5); // κ_10 = −f^(x)_10 / (ε_1 − ε_0)
/// assert_eq!((kappa[3], most), (0.2 / 0.5, 0.4));
/// assert!(pairs.is_empty());
/// // Under PC a pair 5e-5 Eh apart is within the reach: recorded, not divided.
/// let close = [-1.0, 0.0, 0.0, -1.0 + 5e-5];
/// let mut kappa = [0.0; 9];
/// kappa_oo(&f, (&close, &[]), (&tangent, &[]), (0, true), &mut kappa, &mut pairs).unwrap();
/// assert_eq!((kappa[1], pairs.len(), pairs[0].f), (0.0, 1, 0.2));
/// ```
///
/// # Errors
/// `Numerical` for an off-diagonal |f_pq| above 1e-8 at the point, naming
/// the pair; and under SC for a pair under the 1e-6 Eh floor whose
/// |f^(x)_pq| passes 1e-8, naming the pair, the gap, f^(x)_pq and the
/// coordinate.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(value.0.len(), f.counts.core * f.counts.core)
        && eq!(tangent.0.len(), value.0.len()),
    "the core blocks are n_core²"
)]
#[debug_requires(
    eq!(value.1.len(), f.counts.virt * f.counts.virt)
        && eq!(tangent.1.len(), value.1.len()),
    "the virtual blocks are n_virt²"
)]
#[debug_requires(eq!(kappa.len(), f.n_mo() * f.n_mo()), "κ is n_mo²")]
pub fn kappa_oo(
    f: &Functional,
    value: (&[f64], &[f64]),
    tangent: (&[f64], &[f64]),
    (coordinate, pc): (usize, bool),
    kappa: &mut [f64],
    pairs: &mut Vec<Degenerate>,
) -> Result<f64> {
    let m = f.n_mo();
    let (nc, v0) = (f.counts.core, f.counts.core + f.counts.act);
    let mut most = 0.0_f64;
    for (first, width, at, along) in [
        (0, nc, value.0, tangent.0),
        (v0, f.counts.virt, value.1, tangent.1),
    ] {
        let eps = |p: usize| at[p * (width + 1)];
        for p in 0..width {
            for q in 0..width {
                let f_pq = at[q + width * p];
                if p != q && f_pq.abs() > CANONICAL {
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: f_{},{} is {f_pq:.2e} (past {CANONICAL:e}): the core \
                         and the virtuals are not canonical",
                        first + p,
                        first + q
                    )));
                }
            }
        }
        // PC's taken pairs over the block, sorted to be looked up.
        let mut taken = match pc {
            true => taken_pairs(&(0..width).map(eps).collect::<Vec<_>>()),
            false => Vec::new(),
        };
        taken.sort_unstable();
        for p in 1..width {
            for q in 0..p {
                let f_pq = 0.5 * (along[q + width * p] + along[p + width * q]);
                let gap = eps(p) - eps(q);
                let (op, oq) = (first + p, first + q);
                if gap.abs() < GAP_FLOOR || taken.binary_search(&[p, q]).is_ok() {
                    if pc {
                        pairs.push(Degenerate {
                            coordinate,
                            p: op,
                            q: oq,
                            gap,
                            f: f_pq,
                            split: 0.5 * (along[p * (width + 1)] - along[q * (width + 1)]),
                        });
                        continue;
                    }
                    if f_pq.abs() <= ZERO_SOURCE {
                        continue;
                    }
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: orbitals {op} and {oq} are {:.2e} Eh apart (floor \
                         {GAP_FLOOR:e}) and f^(x)_pq is {f_pq:.2e} along coordinate {coordinate} \
                         (past {ZERO_SOURCE:e}): their κ_oo is not determined by the state, and \
                         SC is not invariant to it",
                        gap.abs()
                    )));
                }
                let value = -f_pq / gap;
                kappa[op + m * oq] = value;
                kappa[oq + m * op] = -value;
                most = most.max(value.abs());
            }
        }
    }
    Ok(most)
}

/// The `(device, pinned)` doubles of scratch [`tangents`] takes over a CI
/// vector of `n_det` determinants for a run of `count` coordinates: the
/// transform's matrix and κ_oo's, `(1 + count) n_mo²`, the builders'
/// tangent's value and its `count` directions,
/// `(1 + count)` [`Functional::outputs_len`], beside
/// [`Functional::tangent_scratch`]'s; and the host end, the most of the
/// builders' tangent's, κ_oo's `count n_mo²` going up and f's blocks coming
/// down.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian_tangents::tangents_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
/// let (device, pinned) = tangents_scratch(&f, 36, 3).unwrap();
/// assert_eq!(device, 4 * 11 * 11 + 4 * f.outputs_len() + f.tangent_scratch(36).unwrap().0);
/// assert!(pinned >= 3 * 11 * 11);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s.
pub fn tangents_scratch(f: &Functional, n_det: usize, count: usize) -> Result<(usize, usize)> {
    let m2 = f.n_mo() * f.n_mo();
    let (device, pinned) = f.tangent_scratch(n_det)?;
    let blocks = f.counts.core.pow(2) + f.counts.virt.pow(2);
    Ok((
        (1 + count) * (m2 + f.outputs_len()) + device,
        pinned.max(count * m2).max(blocks),
    ))
}

/// One-index transform by `t` (`n_mo²`, column-major) onto `h_out` and
/// `b_out`: `tᵀ h + h t`, and per Q `B_Q t + tᵀ B_Q`.
fn one_index(
    gpu: &GpuResources,
    (m, q): (i32, i32),
    (h_mo, b_mo): (&Part<'_, f64>, &Part<'_, f64>),
    t: &impl DeviceSlice<f64>,
    (h_out, b_out): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let qm = q * m;
    gpu.gemm(OP_T, OP_N, m, m, m, 1.0, t, m, h_mo, m, 1.0, h_out, m)?;
    gpu.gemm(OP_N, OP_N, m, m, m, 1.0, h_mo, m, t, m, 1.0, h_out, m)?;
    gpu.gemm(OP_N, OP_N, qm, m, m, 1.0, b_mo, qm, t, m, 1.0, b_out, qm)?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        q,
        m,
        m,
        1.0,
        b_mo,
        q,
        i64::from(qm),
        t,
        m,
        0,
        1.0,
        b_out,
        q,
        i64::from(qm),
        m,
    )
}

/// The total tangent t_x of a run of `k` coordinates from `first` (the
/// module's doc) into the caller's stacks, on `gpu`'s stream: `h_dot` and
/// `kappa` `n_mo²` a coordinate (κ column-major, κ_pq at `p + n_mo q`),
/// `b_dot` `n_aux n_mo²` in `b_mo`'s layout; ċ^x is `z_c` as it stands.
/// The point is the builders' tangent's: `h_mo` (`Cᵀ h C`), `b_mo` (B over
/// every orbital, `[p][q][Q]`) and the unit CI vector `vector` over
/// `alpha` and `beta`, C's core and virtuals canonical. `(h_x, tau, w)` are
/// the run's [`crate::derivative::Tenants::integrals`], `n_mo²`, `n_mo²`
/// and `n_aux n_mo²` a coordinate; `(z_o, z_c)` its CP-CASSCF columns, the
/// packed pairs ([`Pairs`]) and the determinants a coordinate. `pc` takes
/// PC's degenerate-pair rule. `scratch` holds [`tangents_scratch`]'s
/// device doubles and `host` its pinned ones; the call waits on the stream
/// for each read and for κ_oo's upload.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch or a host
/// end under [`tangents_scratch`]'s; `Unsupported` for `n_aux n_mo` past
/// the BLAS's 32-bit extents; [`kappa_oo`]'s, naming the coordinate;
/// [`builders_tangent`]'s; a gemm's, a geam's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * h_mo.len()),
    "h_MO is n_mo² and B_MO n_aux n_mo²"
)]
#[debug_requires(
    eq!(h_x.len() % (f.n_mo() * f.n_mo()), 0) && eq!(tau.len(), h_x.len())
        && eq!(w.len(), f.counts.aux * h_x.len()),
    "h^x and τ^x are whole n_mo² coordinates and W^x n_aux n_mo² each"
)]
#[debug_requires(
    eq!(
        z_o.len() * f.n_mo() * f.n_mo(),
        h_x.len()
            * (f.counts.core * (f.n_mo() - f.counts.core)
                + f.counts.act * f.counts.virt)
    ) && eq!(z_c.len() * f.n_mo() * f.n_mo(), h_x.len() * vector.len()),
    "λ^x is the pairs and the determinants a coordinate"
)]
#[debug_requires(
    eq!(h_dot.len(), h_x.len()) && eq!(kappa.len(), h_x.len()) && eq!(b_dot.len(), w.len()),
    "the stacks are the run's"
)]
#[debug_requires(le!(1, f.counts.act), "an active space")]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the run's integrals and columns, and the three stacks"
)]
#[track_caller]
pub fn tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    (h_x, tau, w): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (z_o, z_c): (Part<'_, f64>, Part<'_, f64>),
    (first, pc): (usize, bool),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Response> {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, qm2) = (m * m, q * m * m);
    let k = h_x.len() / m2;
    let n_det = vector.len();
    let (device, pinned) = tangents_scratch(f, n_det, k)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < device || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 tangents: the scratch is {} doubles and the host end {room}, under the \
             {device} and {pinned} a run of {k} takes",
            scratch.len()
        )));
    }
    let extents = i32::try_from(q * m)
        .ok()
        .zip(i32::try_from(m).ok())
        .zip(i32::try_from(q).ok());
    let Some(((_, mi), qi)) = extents else {
        return Err(Error::unsupported(format!(
            "nevpt2 tangents: n_aux {q} times n_mo {m} is past the BLAS's 32-bit extents"
        )));
    };
    let pairs = Pairs::new(m, f.counts.core, f.counts.act)?;
    let len = f.outputs_len();
    let point = (&h_mo, &b_mo);
    let sizes = ((m, q), (mi, qi));

    let (mut t, mut rest) = split_at_mut(scratch, m2);
    let (mut koo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut value, mut rest) = split_at_mut(&mut rest, len);
    let (mut along, mut work) = split_at_mut(&mut rest, k * len);

    // Everything but κ_oo: h^x and W^x, and their transform by τ^x + κ_nr^x.
    nonredundant(
        gpu,
        &pairs,
        sizes,
        point,
        (&h_x, &tau, &w, &z_o),
        (&mut *h_dot, &mut *b_dot, &mut *kappa),
        &mut t,
    )?;

    // f's inactive blocks at the point and their change along that.
    let (value_f, along_f) = {
        let (at, dirs) = builders_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            (alpha, beta),
            vector,
            (
                part(&*h_dot, 0, k * m2),
                part(&*b_dot, 0, k * qm2),
                part(&z_c, 0, k * n_det),
            ),
            (&mut value, &mut along),
            host,
            &mut work,
        )?;
        let value_f = (read(gpu, host, &at.f_core)?, read(gpu, host, &at.f_virt)?);
        let along_f = dirs
            .iter()
            .map(|d| Ok((read(gpu, host, &d.f_core)?, read(gpu, host, &d.f_virt)?)))
            .collect::<Result<Vec<_>>>()?;
        (value_f, along_f)
    };

    inactive(
        gpu,
        f,
        point,
        sizes,
        (&value_f, &along_f),
        (first, pc),
        (h_dot, b_dot, kappa),
        (&mut t, &mut koo),
        host,
    )
}

/// `(n_mo, n_aux)` and the same as the BLAS's extents.
type Sizes = ((usize, usize), (i32, i32));

/// f's core and virtual blocks, row-major, as [`kappa_oo`] reads them.
type Blocks = (Vec<f64>, Vec<f64>);

/// Step 1's orbital half over a run of coordinates, `h_x.len() / n_mo²` of
/// them: κ_nr^x unpacked from `z_o` into `kappa`, and ḣ^x = h^x +
/// O(h, τ^x + κ_nr^x) and Ḃ^x = W^x + O(B, τ^x + κ_nr^x) into `h_dot` and
/// `b_dot`, through `t`, `n_mo²`.
fn nonredundant(
    gpu: &GpuResources,
    pairs: &Pairs,
    ((m, q), (mi, qi)): Sizes,
    point: (&Part<'_, f64>, &Part<'_, f64>),
    (h_x, tau, w, z_o): (
        &Part<'_, f64>,
        &Part<'_, f64>,
        &Part<'_, f64>,
        &Part<'_, f64>,
    ),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    t: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m2, qm2) = (m * m, q * m * m);
    let count = pairs.count();
    for j in 0..h_x.len() / m2 {
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        pairs.unpack(gpu, &part(z_o, j * count, count), &mut kappa_j)?;
        let tau_j = part(tau, j * m2, m2);
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &tau_j, mi, 1.0, &kappa_j, mi, t, mi,
        )?;
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        gpu.stream().copy_device(&mut h_j, &part(h_x, j * m2, m2))?;
        gpu.stream().copy_device(&mut b_j, &part(w, j * qm2, qm2))?;
        one_index(gpu, (mi, qi), point, &*t, (&mut h_j, &mut b_j))?;
    }
    Ok(())
}

/// Step 3 over a run of coordinates, one a direction of `along_f`: κ_oo by
/// [`kappa_oo`] from f's blocks `value_f` at the point and their changes
/// `along_f`, up in one copy into `koo` (`n_mo²` a coordinate), its
/// transform onto `h_dot` and `b_dot`, and `kappa` the total, through `t`.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, f's blocks, the rule, the three stacks and the two scratches"
)]
#[track_caller]
fn inactive<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    point: (&Part<'_, f64>, &Part<'_, f64>),
    ((m, q), (mi, qi)): Sizes,
    (value_f, along_f): (&Blocks, &[Blocks]),
    (first, pc): (usize, bool),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (t, koo): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    host: &mut Option<H>,
) -> Result<Response> {
    let (m2, qm2) = (m * m, q * m * m);
    let k = along_f.len();
    // κ_oo a coordinate under the rule, up in one copy.
    let mut out = Response::default();
    let mut end = crate::home(host, "nevpt2 tangents'");
    end[..k * m2].fill(0.0);
    for (j, (core, virt)) in along_f.iter().enumerate() {
        let most = kappa_oo(
            f,
            (&value_f.0, &value_f.1),
            (core, virt),
            (first + j, pc),
            &mut end[j * m2..(j + 1) * m2],
            &mut out.degenerate,
        )?;
        out.max_kappa_oo = out.max_kappa_oo.max(most);
    }
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(koo, 0, k * m2), end)?
    )?);

    // κ_oo's transform onto ḣ and Ḃ, and κ the total.
    for j in 0..k {
        let koo_j = part(&*koo, j * m2, m2);
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        one_index(gpu, (mi, qi), point, &koo_j, (&mut h_j, &mut b_j))?;
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        gpu.stream().copy_device(t, &kappa_j)?;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &*t,
            mi,
            1.0,
            &koo_j,
            mi,
            &mut kappa_j,
            mi,
        )?;
    }
    Ok(out)
}

/// What [`qd_tangents`] reports beside the stacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdResponse {
    /// Every pair of roots' rotation θ^x_sr, the coefficient of c_s in ċ_r,
    /// over the pairs r < s in row order, a coordinate after another: the
    /// CP solve's Θ at a pair of unequal weights, Eq. `qd-theta`'s at an
    /// equal one.
    pub theta: Vec<f64>,
    /// The largest |θ| over the run.
    pub max_theta: f64,
    /// κ_oo's at f^SA: PC's pairs under the floor, and the largest |κ_oo|.
    pub inactive: Response,
}

/// Two roots under the root-gap floor, 1e-8 Eh, refused before anything
/// runs, naming both.
fn root_gaps(energies: &[f64]) -> Status {
    for (r, e_r) in energies.iter().enumerate() {
        for (s, e_s) in energies.iter().enumerate().skip(r + 1) {
            let gap = (e_r - e_s).abs();
            if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "nevpt2 QD tangents: roots {r} and {s} are {gap:.3e} Eh apart, under \
                     {ROOT_GAP_FLOOR:.0e}: their rotation divides by the gap"
                )));
            }
        }
    }
    Ok(())
}

/// Every pair of roots' rotation along one coordinate (the module's "Over
/// a state average", step 2): at a pair of unequal weights the CP solve's
/// Θ, the next of `cp` (the rotating pairs' in [`rotating_pairs`]' order),
/// and at an equal pair Eq. `qd-theta`'s θ_sr = 𝓗_sr / (E_r − E_s), 𝓗_sr
/// its element of `coupling`, the change of ⟨c_s|H|c_r⟩ along step 1,
/// over every pair r < s in row order. `coordinate` names the coordinate.
///
/// ```
/// use fb_mcscf::nevpt2::hessian_tangents::theta;
///
/// // Roots 0 and 1 at equal weights, root 2 apart: Θ_20 and Θ_21 the
/// // solve's, θ_10 = 𝓗_10 / (E_0 − E_1).
/// let got = theta((&[0.4, 0.4, 0.2], &[-1.0, -0.5, -0.25]), (&[0.3, -0.2], &[0.25, 9.0, 9.0]), 0);
/// assert_eq!(got.unwrap(), [-0.5, 0.3, -0.2]);
/// ```
///
/// # Errors
/// `Numerical` for two roots under 1e-8 Eh apart, naming both, and for a
/// rotation past 10 per bohr, naming the pair and the coordinate.
#[debug_requires(eq!(weights.len(), energies.len()), "an energy a root")]
#[debug_requires(
    eq!(cp.len(), rotating_pairs(weights).filter(|&p| p).count()),
    "Θ is the rotating pairs'"
)]
#[debug_requires(
    eq!(2 * coupling.len(), weights.len() * weights.len().saturating_sub(1)),
    "𝓗 is every pair's"
)]
pub fn theta(
    (weights, energies): (&[f64], &[f64]),
    (cp, coupling): (&[f64], &[f64]),
    coordinate: usize,
) -> Result<Vec<f64>> {
    root_gaps(energies)?;
    let n = energies.len();
    let mut solved = cp.iter();
    (0..n)
        .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
        .zip(rotating_pairs(weights))
        .zip(coupling)
        .map(|(((r, s), rotates), h)| {
            let value = if rotates {
                solved.next().copied().unwrap_or(0.0)
            } else {
                h / (energies[r] - energies[s])
            };
            if !value.is_finite() || value.abs() > MAX_ROTATION {
                return Err(Error::numerical(format!(
                    "nevpt2 QD tangents: roots {r} and {s} rotate into each other at {:.3e} per \
                     bohr along coordinate {coordinate} (past {MAX_ROTATION}): too near a \
                     degeneracy for the QD states to have a Hessian",
                    value.abs()
                )));
            }
            Ok(value)
        })
        .collect()
}

/// The `(device, pinned)` doubles of scratch [`qd_tangents`] takes over
/// `roots` CI vectors of `n_det` determinants for a run of `count`
/// coordinates: [`tangents_scratch`]'s transform and κ_oo matrices, a
/// rotation matrix `roots²` a coordinate, [`qd_outputs_len`] for the QD
/// builders' value and each direction, beside the more of
/// [`Functional::tangent_scratch`]'s and a transition γ and Γ with
/// `fb_ci::rdm::trans_rdm12`'s scratch; and the host end, the most of the
/// builders' tangent's, the uploads' and the reads'.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian_tangents::{qd_tangents_scratch, tangents_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::tangent::qd_outputs_len;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
/// let (device, pinned) = qd_tangents_scratch(&f, 36, 3, 2).unwrap();
/// assert!(device >= 3 * 11 * 11 + 2 * 9 + 3 * qd_outputs_len(&f, 3) + f.tangent_scratch(36).unwrap().0);
/// assert!(pinned >= tangents_scratch(&f, 36, 2).unwrap().1);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s.
pub fn qd_tangents_scratch(
    f: &Functional,
    n_det: usize,
    roots: usize,
    count: usize,
) -> Result<(usize, usize)> {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let (a2, a4) = (a * a, a.pow(4));
    let (device, pinned) = f.tangent_scratch(n_det)?;
    let transition = a2 + a4 + fb_ci::rdm::scratch_len(a, n_det);
    let blocks = f.counts.core.pow(2) + f.counts.virt.pow(2);
    Ok((
        (1 + count) * (m2 + qd_outputs_len(f, roots))
            + count * roots * roots
            + device.max(transition),
        pinned
            .max(count * m2)
            .max(count * roots * roots)
            .max(blocks)
            .max(a2 + a4),
    ))
}

/// `c_dot` += every coordinate's rotation (`theta`, every pair of the `n`
/// roots a coordinate, as [`QdResponse::theta`]): ċ_r += θ_sr c_s and
/// ċ_s −= θ_sr c_r, one gemm a coordinate over the roots `vectors`
/// (`n_det` each, `n_det` the BLAS's extent) by the `n × n` matrix up in
/// `rot`.
fn rotate<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (n, n_det): (usize, i32),
    theta: &[f64],
    vectors: &impl DeviceSlice<f64>,
    (rot, c_dot): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    host: &mut Option<H>,
) -> Status {
    let (n2, pairs) = (n * n, n * n.saturating_sub(1) / 2);
    let k = theta.len() / pairs.max(1);
    if pairs == 0 || theta.iter().all(|t| *t == 0.0) {
        return Ok(());
    }
    let mut end = crate::home(host, "nevpt2 QD tangents'");
    end[..k * n2].fill(0.0);
    for (j, column) in theta.chunks_exact(pairs).enumerate() {
        let at = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
        for ((r, s), value) in at.zip(column) {
            // T[s, r] = θ_sr and T[r, s] = −θ_sr, column-major.
            end[j * n2 + s + n * r] = *value;
            end[j * n2 + r + n * s] = -value;
        }
    }
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(rot, 0, k * n2), end)?
    )?);
    let (ni, len) = (n as i32, n_det as usize * n);
    for j in 0..k {
        gpu.gemm(
            OP_N,
            OP_N,
            n_det,
            ni,
            ni,
            1.0,
            vectors,
            n_det,
            &part(&*rot, j * n2, n2),
            ni,
            1.0,
            &mut part_mut(&mut *c_dot, j * len, len),
            n_det,
        )?;
    }
    Ok(())
}

/// The QD-NEVPT2 Hessian's parameter response and total tangent over a
/// state average (the module's "Over a state average") of a run of `k`
/// coordinates from `first`, on `gpu`'s stream: [`tangents`]' with the
/// roots `vectors` (root r at `r n_det`, unit, orthonormal, eigenvectors
/// of H at `energies`, their weights `weights`) in place of one, f^SA in
/// place of f, and the rotations of the roots among themselves. `z_c` is
/// the CP-SA-CASSCF columns' ξ, every root's off every root, `(k n + r)
/// n_det` as [`qd_builders_tangent`] lays them out, and `cp` its Θ, the
/// rotating pairs' a coordinate in [`rotating_pairs`]' order, and `w_dot`
/// the weight slot, ẇ^x_r at `r + n j` ([`weight_tangents`]' over the
/// run), which f^SA's tangent, and so κ_oo, takes as γ̇_SA += Σ_r ẇ_r γ_r
/// (the module's "Dynamic weights"), `None` at fixed weights; `c_dot`
/// takes ċ_r = ξ_r + Σ_s θ_sr c_s in `z_c`'s layout. C's core and
/// virtuals are canonical in f^SA. `scratch` holds
/// [`qd_tangents_scratch`]'s device doubles and `host` its pinned ones;
/// the call waits on the stream for each read and each upload. At one root
/// of weight 1 it is [`tangents`].
///
/// # Errors
/// `Numerical`, before anything is enqueued, for two roots under 1e-8 Eh
/// apart, naming both; `InvalidConfig`, before anything is enqueued, for a
/// scratch or a host end under [`qd_tangents_scratch`]'s; `Unsupported`
/// for `n_aux n_mo` or `n_det` past the BLAS's 32-bit extents; [`theta`]'s
/// bound, naming the pair and the coordinate; [`kappa_oo`]'s, at f^SA,
/// naming the coordinate; [`qd_builders_tangent`]'s and
/// `fb_ci::rdm::trans_rdm12`'s; a gemm's, a geam's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(weights.len(), energies.len()) && le!(1, weights.len()),
    "a root at least, an energy a root"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * alpha.strings().len() * beta.strings().len()),
    "the roots are every determinant each"
)]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * h_mo.len()),
    "h_MO is n_mo² and B_MO n_aux n_mo²"
)]
#[debug_requires(
    eq!(h_x.len() % (f.n_mo() * f.n_mo()), 0) && eq!(tau.len(), h_x.len())
        && eq!(w.len(), f.counts.aux * h_x.len()),
    "h^x and τ^x are whole n_mo² coordinates and W^x n_aux n_mo² each"
)]
#[debug_requires(
    eq!(
        z_o.len() * f.n_mo() * f.n_mo(),
        h_x.len()
            * (f.counts.core * (f.n_mo() - f.counts.core)
                + f.counts.act * f.counts.virt)
    ) && eq!(z_c.len() * f.n_mo() * f.n_mo(), h_x.len() * vectors.len())
        && eq!(
            cp.len() * f.n_mo() * f.n_mo(),
            h_x.len() * rotating_pairs(weights).filter(|&p| p).count()
        ),
    "λ^x is the pairs, every root's determinants and the rotating pairs a coordinate"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_x.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_x.len() * weights.len()
    ),
    "ẇ is one number a root and coordinate"
)]
#[debug_requires(
    w_dot.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each coordinate's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(h_dot.len(), h_x.len()) && eq!(kappa.len(), h_x.len()) && eq!(b_dot.len(), w.len())
        && eq!(c_dot.len(), z_c.len()),
    "the stacks are the run's"
)]
#[debug_requires(le!(1, f.counts.act), "an active space")]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the roots, the run's integrals and columns, and the four stacks"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, then the three steps in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "λ^x's three parts and the weight slot, as the builders' tangent takes the slot"
)]
#[track_caller]
pub fn qd_tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, energies): (&[f64], &[f64]),
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_x, tau, w): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (z_o, z_c, cp, w_dot): (Part<'_, f64>, Part<'_, f64>, &[f64], Option<&[f64]>),
    (first, pc): (usize, bool),
    (h_dot, b_dot, c_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdResponse> {
    root_gaps(energies)?;
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, qm2, a2, a4) = (m * m, q * m * m, a * a, a.pow(4));
    let k = h_x.len() / m2;
    let n_det = vectors.len() / n;
    let (device, pinned) = qd_tangents_scratch(f, n_det, n, k)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < device || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 QD tangents: the scratch is {} doubles and the host end {room}, under the \
             {device} and {pinned} a run of {k} over {n} roots takes",
            scratch.len()
        )));
    }
    let extents = i32::try_from(q * m)
        .ok()
        .zip(i32::try_from(m).ok())
        .zip(i32::try_from(q).ok())
        .zip(i32::try_from(n_det * n).ok());
    let Some((((_, mi), qi), _)) = extents else {
        return Err(Error::unsupported(format!(
            "nevpt2 QD tangents: n_aux {q} times n_mo {m}, or {n} roots of {n_det} \
             determinants, are past the BLAS's 32-bit extents"
        )));
    };
    let n_det32 = n_det as i32;
    let pairs = Pairs::new(m, f.counts.core, f.counts.act)?;
    let len = qd_outputs_len(f, n);
    let point = (&h_mo, &b_mo);
    let sizes = ((m, q), (mi, qi));
    let n_pairs = n * (n - 1) / 2;
    let n_rot = cp.len() / k.max(1);
    let rotates: Vec<bool> = rotating_pairs(weights).collect();

    let (mut t, mut rest) = split_at_mut(scratch, m2);
    let (mut koo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut rot, mut rest) = split_at_mut(&mut rest, k * n * n);
    let (mut value, mut rest) = split_at_mut(&mut rest, len);
    let (mut along, mut work) = split_at_mut(&mut rest, k * len);

    // Step 1: κ_nr's transform, and ċ = ξ + the CP solve's rotations.
    nonredundant(
        gpu,
        &pairs,
        sizes,
        point,
        (&h_x, &tau, &w, &z_o),
        (&mut *h_dot, &mut *b_dot, &mut *kappa),
        &mut t,
    )?;
    gpu.stream()
        .copy_device(&mut part_mut(&mut *c_dot, 0, z_c.len()), &z_c)?;
    let solved: Vec<f64> = (0..k)
        .flat_map(|j| {
            let mut column = cp[j * n_rot..(j + 1) * n_rot].iter();
            rotates.iter().map(move |r| {
                if *r {
                    column.next().copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            })
        })
        .collect();
    rotate(
        gpu,
        (n, n_det32),
        &solved,
        vectors,
        (&mut rot, &mut *c_dot),
        host,
    )?;

    // The QD builders at the point and along that: f^SA's blocks, and the
    // active Hamiltonian's change, h1e's and (tu|vw)'s.
    let (value_f, along_f, hamiltonian) = {
        let (at, dirs) = qd_builders_tangent(
            gpu,
            f,
            weights,
            (h_mo, b_mo),
            (alpha, beta),
            vectors,
            (
                part(&*h_dot, 0, k * m2),
                part(&*b_dot, 0, k * qm2),
                part(&*c_dot, 0, z_c.len()),
            ),
            w_dot,
            (&mut value, &mut along),
            host,
            &mut work,
        )?;
        let value_f = (
            read(gpu, host, &at.shared.f_core)?,
            read(gpu, host, &at.shared.f_virt)?,
        );
        let mut along_f = Vec::new();
        let mut hamiltonian = Vec::new();
        for d in &dirs {
            along_f.push((
                read(gpu, host, &d.shared.f_core)?,
                read(gpu, host, &d.shared.f_virt)?,
            ));
            let built = &d.shared.built;
            hamiltonian.push((
                read(gpu, host, &built.get(Field::H1e))?,
                read(gpu, host, &built.get(Field::Eri))?,
            ));
        }
        (value_f, along_f, hamiltonian)
    };

    // Step 2: the equal pairs' transition γ and Γ, PySCF's rdm12
    // convention, then 𝓗 = Σ ḣ1e γ + ½ Σ (tu|vw)˙ Γ (both integrals
    // symmetric, so their layout and the RDMs' row-major one dot flat), θ
    // every pair's, and the equal pairs' onto ċ.
    let at = || (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    let mut transition = Vec::new();
    for ((r, s), rotating) in at().zip(&rotates) {
        if *rotating {
            transition.push(None);
            continue;
        }
        {
            let (mut gamma, mut rest) = split_at_mut(&mut work, a2);
            let (mut gamma2, mut rdm_work) = split_at_mut(&mut rest, a4);
            fb_ci::rdm::trans_rdm12(
                gpu,
                (alpha, beta),
                CiLayout::Full,
                &part(vectors, s * n_det, n_det),
                &part(vectors, r * n_det, n_det),
                &mut gamma,
                &mut gamma2,
                &mut rdm_work,
            )?;
        }
        transition.push(Some(read(gpu, host, &part(&work, 0, a2 + a4))?));
    }
    let mut out = QdResponse::default();
    for (j, (h1e, eri)) in hamiltonian.iter().enumerate() {
        let coupling: Vec<f64> = transition
            .iter()
            .map(|rdms| {
                rdms.as_ref().map_or(0.0, |g| {
                    let dot =
                        |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                    dot(h1e, &g[..a2]) + 0.5 * dot(eri, &g[a2..])
                })
            })
            .collect();
        let every = theta(
            (weights, energies),
            (&cp[j * n_rot..(j + 1) * n_rot], &coupling),
            first + j,
        )?;
        out.max_theta = every.iter().fold(out.max_theta, |l, x| l.max(x.abs()));
        out.theta.extend(every);
    }
    let equal: Vec<f64> = out
        .theta
        .iter()
        .enumerate()
        .map(|(e, x)| if rotates[e % n_pairs.max(1)] { 0.0 } else { *x })
        .collect();
    rotate(
        gpu,
        (n, n_det32),
        &equal,
        vectors,
        (&mut rot, &mut *c_dot),
        host,
    )?;

    // Step 3: κ_oo at f^SA, taken before step 2's θ, which f^SA does not
    // see; its transform, and κ the total.
    out.inactive = inactive(
        gpu,
        f,
        point,
        sizes,
        (&value_f, &along_f),
        (first, pc),
        (h_dot, b_dot, kappa),
        (&mut t, &mut koo),
        host,
    )?;
    Ok(out)
}

/// A converged dynamic weight under it is refused (`docs/nevpt2_hessian.md`,
/// "Dynamic weights"), the CASSCF Hessian's floor: a CP column's CI rows
/// for root r scale with w_r, so its error at a residual τ grows as
/// τ / w_r.
pub const WEIGHT_FLOOR: f64 = 1e-6;

/// The converged dynamic weights at `energies` against [`WEIGHT_FLOOR`],
/// before anything is formed.
pub(super) fn weight_floor(weights: DynamicWeights, energies: &[f64]) -> Status {
    let w = weights.weights(energies);
    match w.iter().position(|&x| x.is_nan() || x < WEIGHT_FLOOR) {
        Some(r) => Err(Error::numerical(format!(
            "nevpt2 QD Hessian: root {r}'s converged weight {:.3e} at [casscf] \
             dynamic_weights_beta = {} is under the floor {WEIGHT_FLOOR:e}: its CP columns' \
             error grows as the response tolerance over the weight",
            w[r],
            weights.beta()
        ))),
        None => Ok(()),
    }
}

/// ẇ^x into `w_dot` (`R × P` at `r + R x`), the weights' slot of each
/// coordinate's tangent t_x (the module's "Dynamic weights"): with W′ the
/// weights' Jacobian at the roots' `energies` and `total` each root's total
/// first derivative dE_s/dx = e_s^x + g_s·λ^x at `s + R x`,
///
/// ```text
/// ẇ^x_r = Σ_s W′_rs dE_s/dx
/// ```
///
/// summing to 0 over the roots. With no dynamic `weights`, the fixed
/// weights, W′ = 0 and so is ẇ.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mcscf::nevpt2::hessian_tangents::weight_tangents;
///
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let mut w_dot = [0.0; 4];
/// // Raising the upper root alone moves weight onto the lower one.
/// weight_tangents(Some(dw), &[-1.2, -1.0], &[0.0, 1.0, 0.5, 0.5], &mut w_dot).unwrap();
/// assert!(w_dot[0] > 0.0 && (w_dot[0] + w_dot[1]).abs() < 1e-15);
/// // Two roots moving together change no weight.
/// assert!(w_dot[2].abs() < 1e-15 && w_dot[3].abs() < 1e-15);
/// ```
///
/// # Errors
/// `Numerical` for a converged weight under [`WEIGHT_FLOOR`], naming the
/// root, its weight and β.
#[debug_requires(
    le!(1, energies.len()) && eq!(total.len() % energies.len(), 0),
    "a root, and dE_s/dx a root a coordinate"
)]
#[debug_requires(eq!(w_dot.len(), total.len()), "ẇ is dE/dx's shape")]
pub fn weight_tangents(
    weights: Option<DynamicWeights>,
    energies: &[f64],
    total: &[f64],
    w_dot: &mut [f64],
) -> Status {
    let Some(weights) = weights else {
        w_dot.fill(0.0);
        return Ok(());
    };
    weight_floor(weights, energies)?;
    let r = energies.len();
    let jacobian = weights.jacobian(energies);
    for (column, out) in total.chunks_exact(r).zip(w_dot.chunks_exact_mut(r)) {
        for (row, w) in out.iter_mut().enumerate() {
            *w = (0..r).map(|s| jacobian[row + r * s] * column[s]).sum();
        }
    }
    Ok(())
}
