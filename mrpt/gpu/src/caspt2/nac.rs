//! The multistate coupling's matrices over the rotated states and its PT2
//! transition density (`docs/caspt2_gradient.md`, "The coupling").
//!
//! # The numerator h_PQ
//!
//! ```text
//! h_PQ = R_Pᵀ (∇H_eff) R_Q = E[W^PQ]'s derivative      W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ)
//! ```
//!
//! [`pair`] gives W^PQ, of trace 0, so
//! [`Tenants::xms_lagrangian`](super::lagrangian::Tenants::xms_lagrangian)
//! at it leaves the core off (ω = 0) and h_PQ's multipliers, its Z-vector
//! solved at [`Pair::tolerance`]. Its pairs take ζ_rs = 2 V_rs and no
//! CASSCF gap, at equal weights as at others, so two close roots are not
//! refused here. h_PQ is not divided by E_Q − E_P, is h_QP, and carries
//! R_P's sign times R_Q's, as T̃ does: both come from one [`Pair`].
//!
//! # T over the input roots
//!
//! ```text
//! d^CAS = Σ_MN T_MN ⟨M|∇N⟩        T = U T̃ Uᵀ
//! ```
//!
//! [`over_roots`] is T, `fb_mcscf::nac::Tenants::combination`'s, whose CSF
//! part comes with it. [`rotation_lagrangian`] is d^XMS's. Their pair terms
//! `± 2 T_rs / (E_s − E_r)` cancel at equal weights, and each alone diverges
//! where two CASSCF roots meet, so each alone is refused there
//! ([`root_gap`]). Folded into h_PQ's solve ([`Folded`]), neither is formed.
//!
//! # D^PT2
//!
//! ```text
//! D^PT2_xy = Σ_MN T_MN ⟨Ψ¹_M̃|E_xy|Ñ⟩        T = −Tᵀ, over the rotated states
//! ```
//!
//! Ψ¹_M̃ = Σ_t Σ_k y_tk Σ_μ U_M[μ, k] Ω_μ^t |M̃⟩ is state M̃'s solved
//! first-order function. E_xy|Ñ⟩ lies in the first-order space at three
//! blocks alone, each one class's, over whose row t
//!
//! ```text
//! block[t, y] = Σ_M Σ_k y^M_tk (U_Mᵀ S₁(ρ^M))[k, y]        ρ^M = Σ_N T_MN ⟨M̃|E…|Ñ⟩
//! ```
//!
//! S₁ is PC's over ρ^M's dm1 and dm2 ([`crate::nevpt2::nac`]'s table), Sr's
//! for (a, t), Si's for (t, i) and Sir's for (a, i). ρ^M is one transition
//! between M̃ and Σ_N T_MN |Ñ⟩, a ket orthogonal to it.
//!
//! An XDW or RMS state's y^M is over its own frame's core and virtuals
//! ([`RotatedStates::frames`]), so M's share is a block in that frame:
//! D = Σ_M R_M D^M R_Mᵀ.

mod fold;
mod rotation;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part,
    blas_extent, part, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

pub use self::fold::Folded;
pub(in crate::caspt2) use self::fold::add_transition_density;
pub(in crate::caspt2) use self::rotation::rotation_bars;
pub use self::rotation::{Rotation, RotationLagrangian, RotationWork, rotation_lagrangian};
use super::classes::delta_up;
use super::solve::up;
use super::{EffectiveHamiltonian, Solution, Solved, Space};
use crate::class::Class;
use crate::integrals::Counts;
use crate::nevpt2::nac::{
    self as downstream, dm2_hole, pc_shape, rho_work, s1_len, s1_of, weights,
};
pub use crate::nevpt2::nac::{Pair, coupling};

/// Returns the [`Pair`] of `heff`'s states `p` and `q`, bra and ket: W^PQ,
/// T̃^PQ = ½ (R_P R_Qᵀ − R_Q R_Pᵀ) and the gap E_Q − E_P.
///
/// Both matrices are over the **rotated** states, column-major: W^PQ is
/// what the Lagrangian takes and T̃^PQ [`pt2_transition_density`]'s `t`.
/// [`Pair::root_gap`] would read T̃ as the input roots': the gap is
/// [`root_gap`]'s at [`over_roots`].
///
/// ```
/// use fb_mrpt::caspt2::{effective_hamiltonian, nac::pair};
///
/// // Two uncoupled states, the upper first.
/// let heff = effective_hamiltonian(&[-1.0, 0.0, 0.0, -1.5], &[1.0, 0.0, 0.0, 1.0], &[0.0; 4]);
/// let one = pair(&heff, 0, 1).unwrap();
/// assert_eq!(one.w[0] + one.w[3], 0.0); // the core is off
/// assert_eq!((one.w[1].abs(), one.t[1]), (0.5, -one.t[2]));
/// assert_eq!((one.ediff, one.tolerance(1e-10)), (0.5, 0.5e-10));
/// ```
///
/// # Errors
/// `Numerical` naming both states for P or Q within 1e-8 hartree of
/// another.
#[debug_requires(
    lt!(p, heff.energies.len()) && lt!(q, heff.energies.len()),
    "two of the states"
)]
pub fn pair(heff: &EffectiveHamiltonian, p: usize, q: usize) -> Result<Pair> {
    let n = heff.energies.len();
    // R by rows here, by columns there.
    let columns: Vec<f64> = (0..n * n)
        .map(|at| heff.vectors[at % n * n + at / n])
        .collect();
    // `mult_ediff`: a close pair is the eigenvector's `Numerical`, whatever
    // h_PQ is divided by.
    downstream::pair(&heff.energies, &columns, (p, q), true)
}

/// Returns T = U T̃ Uᵀ over the input roots, T̃ the `pair`'s and `u`
/// [`rotation`](super::rotation)'s, row-major.
///
/// T is column-major as T̃ is, T_MN at `M + n N`, antisymmetric to the bit,
/// and T̃ itself at U = 1.
///
/// ```
/// use fb_mrpt::caspt2::{effective_hamiltonian, nac::{over_roots, pair}};
///
/// let one = [1.0, 0.0, 0.0, 1.0];
/// let heff = effective_hamiltonian(&[-1.5, 0.0, 0.0, -1.0], &one, &[0.0; 4]);
/// let pq = pair(&heff, 0, 1).unwrap();
/// assert_eq!(over_roots(&pq, &one), pq.t);
/// // A swap of the two roots turns T over.
/// let swapped = over_roots(&pq, &[0.0, 1.0, 1.0, 0.0]);
/// assert_eq!((swapped[1], swapped[2]), (pq.t[2], pq.t[1]));
/// ```
#[debug_requires(eq!(u.len(), pair.t.len()), "U is over T̃'s states")]
#[must_use]
pub fn over_roots(pair: &Pair, u: &[f64]) -> Vec<f64> {
    let n = u.len().isqrt();
    let element = |m: usize, k: usize| -> f64 {
        (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .map(|(i, j)| {
                pair.t[i + n * j] * (u[m * n + i] * u[k * n + j] - u[m * n + j] * u[k * n + i])
            })
            .sum()
    };
    (0..n * n).map(|at| element(at % n, at / n)).collect()
}

/// The smallest gap |E_N − E_M| over the input roots' pairs that
/// [`over_roots`]' `t` of `pair` couples, at the CASSCF's `energies`;
/// infinite where it couples none.
///
/// d^CAS's, d^XMS's and d^PT2's Z-vectors stop at `fb_mcscf::nac::tolerance`
/// of it.
///
/// ```
/// use fb_mrpt::caspt2::{effective_hamiltonian, nac::{pair, root_gap}};
///
/// let one = [1.0, 0.0, 0.0, 1.0];
/// let heff = effective_hamiltonian(&[-1.5, 0.0, 0.0, -1.0], &one, &[0.0; 4]);
/// let pq = pair(&heff, 0, 1).unwrap();
/// assert_eq!(root_gap(&pq, &pq.t, &[-1.25, -1.0]).unwrap(), 0.25);
/// let e = root_gap(&pq, &pq.t, &[-1.0, -1.0 + 1e-9]).unwrap_err();
/// assert!(e.to_string().contains("CASSCF roots 0 and 1"));
/// ```
///
/// # Errors
/// `Numerical` naming both roots for two that T couples under 1e-8 hartree
/// apart, or whose gap is not finite.
#[debug_requires(eq!(t.len(), energies.len() * energies.len()), "an energy a root")]
pub fn root_gap(pair: &Pair, t: &[f64], energies: &[f64]) -> Result<f64> {
    pair.coupled_gap(t, energies, "caspt2 coupling")
}

/// The rotated states and their solves.
#[derive(Clone, Copy)]
pub struct RotatedStates<'a> {
    /// The orbital spaces.
    pub space: &'a Space,
    /// The α strings' set.
    pub alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    pub beta: &'a DeviceStringSet<'a>,
    /// Every state's parity.
    pub parity: Parity,
    /// The states' CI vectors side by side in the full layout.
    pub rotated: Part<'a, f64>,
    /// Each state's solve.
    pub solutions: &'a [Solution],
    /// The frame each solve is in, as
    /// [`Frames::Fixed`](super::adjoint::Frames::Fixed) has them; `None`
    /// where all are in D's orbitals.
    pub frames: Option<Part<'a, f64>>,
}

/// The classes with a block of D.
const CLASSES: [Class; 3] = [Class::Sr, Class::Si, Class::Sir];

/// A class's block of D as its x and y runs of the orbitals, `(first,
/// count)` each.
fn runs(class: Class, space: &Space) -> [(usize, usize); 2] {
    let c = space.counts;
    let core = (space.frozen, c.core);
    let act = (space.n_core(), c.act);
    let virt = (space.n_core() + c.act, c.virt);
    match class {
        Class::Sr => [virt, act],
        Class::Si => [act, core],
        _ => [virt, core],
    }
}

/// The doubles a class's block takes past ρ: U, `Uᵀ S₁`, the amplitudes,
/// the block, then S₁ and its build's.
fn class_len(class: Class, c: &Counts) -> Result<usize> {
    let (d, n1, tuples) = pc_shape(class, c);
    Ok(d * d + d * n1 + tuples * (d + n1) + s1_len(class, c)?)
}

/// The `(device, pinned)` doubles of scratch [`pt2_transition_density`]
/// takes over `space` and vectors of `n_det` determinants at `parity`.
///
/// On the device: δ, ρ's dm1, dm2 and dm2_h, a framed state's share and
/// its turn's half, then the more of the transition's build, its ket and its
/// dm3 with it, and a class's block; pinned, a class's U or amplitudes.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::caspt2::{Space, nac::pt2_transition_density_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
/// let (device, pinned) = pt2_transition_density_scratch(&space, 4, Parity::None).unwrap();
/// // δ and ρ, and Sir's amplitudes, a double a mode of each of 6 tuples.
/// assert!(device > 2 * 4 + 2 * 16 + 6 * 8 && pinned >= 6 * 8);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn pt2_transition_density_scratch(
    space: &Space,
    n_det: usize,
    parity: Parity,
) -> Result<(usize, usize)> {
    let c = space.counts;
    let a = c.act;
    if a == 0 {
        return Ok((0, 0));
    }
    let build = n_det + a.pow(6) + rdm3_scratch_len(a, n_det, 1, parity);
    let (mut work, mut pinned) = (build.max(rho_work(a)?), a * a);
    for class in CLASSES {
        let (d, _, tuples) = pc_shape(class, &c);
        work = work.max(class_len(class, &c)?);
        pinned = pinned.max(d * d.max(tuples));
    }
    let turned = 2 * space.n_mo().pow(2);
    Ok((2 * a * a + 2 * a.pow(4) + turned + work, pinned))
}

/// Writes the transition density D^PT2 of `of` at `t` into `out` (the
/// module's definition).
///
/// `t` is T column-major, T_MN at `M + n N`, bra M, and `out` is D over
/// every orbital, `n_mo²` column-major, D_xy at `x + n_mo y`: the layouts
/// `fb_mcscf::nac` takes T and D^X in. Outside (t, i), (a, t) and (a, i),
/// and at a frozen core orbital, D is exactly zero. A state's amplitudes
/// are read as its [`Solution::amplitudes`], shifted where the solve was.
///
/// # Errors
/// `InvalidConfig` for a T not n × n, not finite or not antisymmetric to
/// 1e-12 of its largest element, or for `scratch` or `host` under
/// [`pt2_transition_density_scratch`]'s; `Unsupported` for string sets over
/// a RAS space; each before anything is enqueued. Then the transition
/// RDMs' build's, a contraction's, an enqueue's or a read's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(of.rotated.len(), of.solutions.len() * of.alpha.strings().len() * of.beta.strings().len())
        && eq!(of.alpha.n_orbitals(), of.space.counts.act),
    "a full-layout vector a solve, over the active orbitals"
)]
#[debug_requires(eq!(out.len(), of.space.n_mo().pow(2)), "D is n_mo × n_mo")]
#[debug_requires(
    of.frames.is_none_or(|r| r.len() == of.solutions.len() * of.space.n_mo().pow(2)),
    "a frame a state"
)]
#[track_caller]
pub fn pt2_transition_density<H>(
    gpu: &GpuResources,
    of: &RotatedStates<'_>,
    t: &[f64],
    out: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let who = "caspt2::nac::pt2_transition_density";
    let (n, a) = (of.solutions.len(), of.space.counts.act);
    let t = weights(who, t, n)?;
    if of.alpha.dimensions().is_some() {
        return Err(Error::unsupported(format!(
            "{who}: a RAS reference has no coupling"
        )));
    }
    let n_det = of.rotated.len() / n.max(1);
    let need = pt2_transition_density_scratch(of.space, n_det, of.parity)?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need.0 || host_len < need.1 {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {} and {} \
             it takes",
            scratch.len(),
            need.0,
            need.1
        )));
    }
    gpu.stream().zero(out)?;
    if a == 0 {
        return Ok(());
    }
    let (a2, a4, mo) = (a * a, a.pow(4), of.space.n_mo());
    let (mut delta, mut rest) = split_at_mut(scratch, a2);
    let (mut dm1, mut rest) = split_at_mut(&mut rest, a2);
    let (mut dm2, mut rest) = split_at_mut(&mut rest, a4);
    let (mut hole, mut rest) = split_at_mut(&mut rest, a4);
    let (mut own, mut rest) = split_at_mut(&mut rest, mo * mo);
    let (mut half, mut work) = split_at_mut(&mut rest, mo * mo);
    delta_up(gpu, a, host, &mut delta)?;
    let vector = |k: usize| part(&of.rotated, k * n_det, n_det);
    for (m, solution) in of.solutions.iter().enumerate() {
        let row = &t[m * n..(m + 1) * n];
        if row.iter().all(|&w| w == 0.0) {
            continue;
        }
        {
            let (mut ket, mut rest) = split_at_mut(&mut work, n_det);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, a.pow(6));
            gpu.stream().zero(&mut ket)?;
            for (k, &w) in row.iter().enumerate() {
                fb_recipes::axpy(gpu, w, &vector(k), &mut ket)?;
            }
            trans_rdm3(
                gpu,
                (of.alpha, of.beta),
                (&vector(m), &ket),
                (of.parity, of.parity),
                (&mut dm1, &mut dm2, &mut dm3),
                &mut rest,
            )?;
        }
        let rho = [part(&dm1, 0, a2), part(&dm2, 0, a4)];
        dm2_hole(gpu, a, rho, part(&delta, 0, a2), &mut hole, &mut work)?;
        let rho = [rho[0], rho[1], part(&hole, 0, a4)];
        let shares = (solution.classes.iter())
            .filter(|basis| CLASSES.contains(&basis.class) && basis.len > 0)
            .map(|basis| Share {
                space: of.space,
                basis,
                amplitudes: &solution.amplitudes[basis.at..basis.at + basis.len],
                rho,
            });
        let Some(frames) = &of.frames else {
            for share in shares {
                add_block(gpu, &share, out, host, &mut work)?;
            }
            continue;
        };
        gpu.stream().zero(&mut own)?;
        for share in shares {
            add_block(gpu, &share, &mut own, host, &mut work)?;
        }
        let r = part(frames, m * mo * mo, mo * mo);
        fb_recipes::congruence(
            gpu,
            (mo, mo, mo, mo),
            (OP_N, &r),
            &own,
            (OP_T, &r),
            (1.0, 1.0),
            &mut half,
            out,
        )?;
    }
    Ok(())
}

/// One state's share of one class's block of D.
struct Share<'a> {
    space: &'a Space,
    basis: &'a Solved,
    /// The state's amplitudes of the class.
    amplitudes: &'a [f64],
    /// ρ's dm1, dm2 and dm2_h.
    rho: [Part<'a, f64>; 3],
}

/// `of` added onto D `out`.
#[track_caller]
fn add_block<H>(
    gpu: &GpuResources,
    of: &Share<'_>,
    out: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (basis, space) = (of.basis, of.space);
    let (class, c) = (basis.class, space.counts);
    let (d, n1, tuples) = pc_shape(class, &c);
    let m = basis.u.len() / d;
    let (mut u, mut rest) = split_at_mut(work, d * m);
    let (mut w, mut rest) = split_at_mut(&mut rest, m * n1);
    let (mut amplitudes, mut rest) = split_at_mut(&mut rest, tuples * m);
    let (mut block, mut rest) = split_at_mut(&mut rest, tuples * n1);
    s1_of(gpu, class, &c, of.rho, &mut rest)?;
    let s1 = part(&rest, 0, d * n1);
    up(gpu, host, &mut u, &basis.u)?;
    up(gpu, host, &mut amplitudes, of.amplitudes)?;
    let what = "caspt2 nac: a class's extent";
    let (di, mi) = (blas_extent(what, d)?, blas_extent(what, m)?);
    let (ni, ti) = (blas_extent(what, n1)?, blas_extent(what, tuples)?);
    // Row-major S₁ is n1 × d column-major: W = Uᵀ S₁ is m × n1, and Wᵀ y
    // the block row-major, a row a tuple.
    gpu.gemm(
        OP_T, OP_T, mi, ni, di, 1.0, &u, di, &s1, ni, 0.0, &mut w, mi,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        ni,
        ti,
        mi,
        1.0,
        &w,
        mi,
        &amplitudes,
        mi,
        0.0,
        &mut block,
        ni,
    )?;
    // Column-major D[x, y] is row-major at [y, x]. Si's rows are y, the
    // others' x.
    let [x, z] = runs(class, space);
    let onto = Block::of(&[space.n_mo(); 2], &[z.0, x.0], &[z.1, x.1]);
    let (onto, dims) = if class == Class::Si {
        (onto, [z.1, x.1])
    } else {
        (onto.permuted(&[1, 0]), [x.1, z.1])
    };
    permute(gpu, 1.0, (&block, &Block::whole(&dims)), 1.0, (out, &onto))
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use crate::caspt2::{effective_hamiltonian, rotation};

    /// Three states' (R_P, R_Q) pair over a U none of whose elements is
    /// zero, and that U.
    fn mixed() -> (super::Pair, Vec<f64>) {
        let (_, u) = rotation(&[-1.0, 0.2, 0.1, 0.2, -0.5, 0.3, 0.1, 0.3, -0.1], 3).unwrap();
        let r = [-1.5, 0.1, 0.2, 0.1, -1.2, 0.3, 0.2, 0.3, -1.0];
        let heff = effective_hamiltonian(&r, &u, &[0.0; 9]);
        (super::pair(&heff, 0, 2).unwrap(), u)
    }

    /// T is ½ [(U R)_P (U R)_Qᵀ − (U R)_Q (U R)_Pᵀ], here by the full product
    /// U T̃ Uᵀ, antisymmetric to the bit and T̃ to the bit at U = 1, where
    /// d^CAS is so `fb_mcscf::nac`'s combination at the pair's own T
    /// (`docs/caspt2_gradient.md`, "The coupling").
    #[test]
    fn t_over_the_roots_is_u_t_ut_and_the_pairs_own_at_the_identity() {
        let (pair, u) = mixed();
        let t = super::over_roots(&pair, &u);
        for m in 0..3 {
            for n in 0..3 {
                let want: f64 = (0..9)
                    .map(|ij| u[m * 3 + ij % 3] * pair.t[ij] * u[n * 3 + ij / 3])
                    .sum();
                assert!((t[m + 3 * n] - want).abs() <= 1e-15, "T_{m}{n}");
                assert_eq!(t[m + 3 * n], -t[n + 3 * m], "T_{m}{n}");
            }
        }
        let one = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(super::over_roots(&pair, &one), pair.t);
    }

    /// Two input roots within 1e-8 hartree that T couples are refused,
    /// naming both, and two it does not couple are not
    /// (`docs/caspt2_gradient.md`, "The coupling").
    #[test]
    fn two_coupled_roots_within_the_floor_are_refused_naming_both() {
        let (pair, u) = mixed();
        let t = super::over_roots(&pair, &u);
        let close = [-1.0, -0.5, -0.5 + 5e-9];
        let e = super::root_gap(&pair, &t, &close).expect_err("a degenerate pair");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 1 and 2"), "{e}");
        let mut apart = t;
        (apart[1 + 3 * 2], apart[2 + 3]) = (0.0, 0.0);
        let gap = super::root_gap(&pair, &apart, &close).expect("no coupled pair is close");
        assert!((gap - 0.5).abs() <= 1e-8, "{gap}");
    }

    /// P or Q within 1e-8 hartree of any state is refused, naming both,
    /// under 1e-10 as over it (`docs/caspt2_gradient.md`, "The coupling").
    #[test]
    fn a_state_of_the_pair_within_the_floor_of_another_is_refused_naming_both() {
        let u = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for gap in [5e-9, 5e-11] {
            let r = [-1.0, 0.0, 0.0, 0.0, -1.0 + gap, 0.0, 0.0, 0.0, -0.5];
            let heff = effective_hamiltonian(&r, &u, &[0.0; 9]);
            for (p, q) in [(0, 1), (1, 0), (1, 2)] {
                let e = super::pair(&heff, p, q).expect_err("a degenerate pair");
                assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
                assert!(e.to_string().contains("states 0 and 1"), "{e}");
            }
        }
    }
}
