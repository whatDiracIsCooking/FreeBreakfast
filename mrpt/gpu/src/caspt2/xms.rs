//! XMS (`docs/caspt2.md`, "The multistate forms"): the
//! roots' transition dm1, the average density at the reference's weights
//! whose Fock ([`super::fock`]) defines H0, the model Fock
//! F_IJ = ⟨I|F̂|J⟩ over that Fock, the rotation U that diagonalizes it, and
//! the rotated roots |Ĩ⟩ = Σ_J |J⟩ U_JI on the device, the couplings
//! between them and H_eff.
//!
//! ```text
//! γ^IJ_tu = ⟨I|E_tu|J⟩                 D = Σ_I w_I γ^II
//! F_IJ    = 2 δ_IJ Σ_i f_ii + Σ_tu f_tu γ^IJ_tu
//! ```
//!
//! U's sign and order convention is [`rotation`]'s. Over a RAS reference
//! F_IJ is over the average's Fock with f_tu whole, before F̂′ is taken
//! (OpenMolcas's order), and each rotated state's H0 over F̂′
//! (`super::multistate`'s "A RAS reference").
//!
//! **The couplings** ([`couplings`]): each rotated state solved in its
//! own perturber space ([`super::solve()`]), C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ is PC's
//! transition entry (`nevpt2::pc`, "A transition entry"): J̃'s U and
//! amplitudes the ket, the right-hand side over pair (J̃, Ĩ)'s transition
//! RDMs from `trans_rdm3`, so `C_IJ = Σ_k x_J,k V_k`, V the transition
//! covariant ⟨Ω_k U_J J̃|H|Ĩ⟩ in J̃'s coordinates. A paired class's
//! amplitudes z are PC's per-tuple ones by T (`T z`, the same function,
//! `super::classes`' "The ± coordinates"); Sijrs's is ⟨Ĩ|J̃⟩ = 0 times its
//! energy. Each ordered pair is evaluated in its ket's frame, the MO
//! blocks, F^I and canonical energies J̃ was solved in: XMS's one average
//! frame for every pair, XDW's and RMS's J̃'s own ([`super::xdw`]).
//!
//! **H_eff** ([`effective_hamiltonian`]), `docs/caspt2.md`'s:
//!
//! ```text
//! H_eff = Uᵀ R U + ½ (C + Cᵀ)      R_IJ = ⟨I|H|J⟩ over the input roots
//! ```
//!
//! C's diagonal each rotated state's corrected E2 ([`Solution::e2`]), so
//! the shifts enter as in the single-state solve. Its eigenvalues
//! ascending are the energies, its eigenvectors V signed as U's, and U V
//! the same states over the input roots.
//!
//! The weights are the reference's, fixed or dynamic: a dynamic one's are
//! [`fb_mcscf::dynamic_weights::DynamicWeights::weights`] at the reference's
//! energies, which reach here through the converged state average alone.

use std::ops::{DerefMut, RangeInclusive};

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm1, trans_rdm3};
use fb_ci::sigma::Layout;
use fb_ci::strings::DeviceStringSet;
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{max_abs, triangle_len};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Pending,
    blas_extent, part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::classes::{fill_rows, front_len, rows_len, rows_scratch, zeros_len};
use super::{CLASSES, Canonical, Inputs, Solution, Space};
use crate::class::{self, Batch, Class};
use crate::class_solve;
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::nevpt2::pc;
use crate::nevpt2::qd::{heff as heff_eigen, pc_effective_hamiltonian};

/// The doubles [`model_dm1`] takes on the device and on the host: one
/// `n_act²` transition dm1 for each pair I ≤ J of `roots`.
///
/// ```
/// assert_eq!(fb_mrpt::caspt2::model_dm1_len(3, 4), 6 * 16);
/// ```
#[must_use]
pub fn model_dm1_len(roots: usize, n_act: usize) -> usize {
    triangle_len(roots) * n_act * n_act
}

/// Builds every transition density γ^IJ of the `roots` vectors of
/// `vectors`, each `rows` long in `layout` side by side, on `gpu`'s
/// stream.
///
/// It runs `trans_rdm1` for each pair I ≤ J into `dm1`
/// ([`model_dm1_len`]'s doubles), in `scratch`
/// (`fb_ci::rdm::scratch_len`'s), read back through `host`
/// ([`model_dm1_len`]'s). Returned on the host row-major `[I][J][t][u]`,
/// `n² n_act²`, γ^JI = γ^IJᵀ, with `host` read.
///
/// # Errors
/// A launch's, a gemv's, an enqueue's or the read's failure.
#[debug_requires(le!(1, roots) && eq!(vectors.len(), roots * rows), "roots vectors of rows")]
#[debug_requires(
    le!(model_dm1_len(roots, sets.0.n_orbitals()), dm1.len())
        && le!(model_dm1_len(roots, sets.0.n_orbitals()), host.len()),
    "dm1 and the host end hold every pair's γ"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "trans_rdm1's operands, the pairs' γ and their host end"
)]
pub fn model_dm1<H>(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    (roots, rows): (usize, usize),
    vectors: &impl DeviceSlice<f64>,
    dm1: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    host: H,
) -> Result<(Vec<f64>, H)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (n, aa) = (roots, sets.0.n_orbitals().pow(2));
    let mut at = 0;
    for i in 0..n {
        for j in i..n {
            let (bra, ket) = (part(vectors, i * rows, rows), part(vectors, j * rows, rows));
            let mut gamma = part_mut(dm1, at * aa, aa);
            trans_rdm1(gpu, sets, layout, &bra, &ket, &mut gamma, scratch)?;
            at += 1;
        }
    }
    let pairs = part(&*dm1, 0, model_dm1_len(n, sets.0.n_orbitals()));
    let host = turn_read!(gpu.stream().download(host, &pairs)?)?;
    let a = sets.0.n_orbitals();
    let pair = |i: usize, j: usize| (i * (2 * n - i + 1)) / 2 + j - i;
    let full = (0..n * n * aa)
        .map(|k| {
            let (ij, tu) = (k / aa, k % aa);
            let (i, j, t, u) = (ij / n, ij % n, tu / a, tu % a);
            match i <= j {
                true => host[pair(i, j) * aa + t * a + u],
                false => host[pair(j, i) * aa + u * a + t],
            }
        })
        .collect();
    Ok((full, host))
}

/// D = Σ_I w_I γ^II of [`model_dm1`]'s `dm1` at `weights`, the reference's,
/// `n_act²`: the density whose Fock defines XMS's H0.
///
/// ```
/// use fb_mrpt::caspt2::average_dm1;
///
/// // Two roots over one active orbital: γ^00 = 2, γ^11 = 0.
/// assert_eq!(average_dm1(&[2.0, 0.3, 0.3, 0.0], &[0.75, 0.25]), vec![1.5]);
/// ```
#[debug_requires(
    le!(1, weights.len()) && eq!(dm1.len() % weights.len().pow(2), 0),
    "an n_act² γ for each ordered pair of the weights' roots"
)]
#[must_use]
pub fn average_dm1(dm1: &[f64], weights: &[f64]) -> Vec<f64> {
    let n = weights.len();
    let aa = dm1.len() / (n * n);
    (0..aa)
        .map(|tu| {
            (0..n)
                .map(|i| weights[i] * dm1[(i * n + i) * aa + tu])
                .sum()
        })
        .collect()
}

/// F_IJ = ⟨I|F̂|J⟩ over the Fock of `canonical` from [`model_dm1`]'s
/// `dm1` of `roots` roots, row-major `n²`, symmetric: E0 on the diagonal,
/// E0^act's sum over γ^IJ off it.
#[debug_requires(
    le!(1, roots) && eq!(dm1.len(), roots * roots * canonical.f_act.len()),
    "an n_act² γ for each ordered pair of roots"
)]
#[must_use]
pub fn model_fock(canonical: &Canonical, dm1: &[f64], roots: usize) -> Vec<f64> {
    let (n, aa) = (roots, canonical.f_act.len());
    let gamma = |i: usize, j: usize| &dm1[(i * n + j) * aa..(i * n + j + 1) * aa];
    (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            match i == j {
                true => canonical.e0(gamma(i, i)),
                // γ^JI = γ^IJᵀ and f_tu is symmetric: the mean of the two
                // orders makes F symmetric to the bit.
                false => 0.5 * (canonical.e0_act(gamma(i, j)) + canonical.e0_act(gamma(j, i))),
            }
        })
        .collect()
}

/// Returns the eigenvalues of the `roots × roots` symmetric `model_fock`
/// ascending and U, row-major `U[J n + I]` = U_JI, by Jacobi on the host.
///
/// U's columns are the eigenvectors in the eigenvalues' order, each signed
/// so its largest-magnitude component is positive. Two eigenvalues within
/// 100 ε n of the largest in magnitude are refused, never rotated
/// arbitrarily.
///
/// ```
/// use fb_mrpt::caspt2::rotation;
///
/// // F = [[1, 0.5], [0.5, 1]]: 0.5 along (1, −1)/√2, 1.5 along (1, 1)/√2.
/// let (values, u) = rotation(&[1.0, 0.5, 0.5, 1.0], 2).unwrap();
/// assert!((values[0] - 0.5).abs() < 1e-15 && (values[1] - 1.5).abs() < 1e-15);
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// // Column 0 ties its two components' magnitudes; the first is the
/// // largest and positive.
/// assert!((u[0] - h).abs() < 1e-15 && (u[2] + h).abs() < 1e-15);
/// assert!((u[1] - h).abs() < 1e-15 && (u[3] - h).abs() < 1e-15);
/// ```
///
/// # Errors
/// `Numerical` naming the pair of rotated states whose eigenvalues lie
/// within 100 ε n of the largest in magnitude.
#[debug_requires(
    le!(1, roots) && eq!(model_fock.len(), roots * roots),
    "F is roots × roots"
)]
pub fn rotation(model_fock: &[f64], roots: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = roots;
    let mut a = model_fock.to_vec();
    let mut vectors = a.clone();
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values: Vec<f64> = order.iter().map(|&k| a[k + n * k]).collect();
    check_gaps(&values)?;
    // Column k of `vectors` (column-major) is eigenvector k; U[J n + I]
    // is column order[I]'s component J, signed by its largest.
    let signs: Vec<f64> = (order.iter())
        .map(|&k| {
            let column = &vectors[k * n..(k + 1) * n];
            column
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b })
                .signum()
        })
        .collect();
    let u = (0..n * n)
        .map(|ji| {
            let (j, i) = (ji / n, ji % n);
            signs[i] * vectors[order[i] * n + j]
        })
        .collect();
    Ok((values, u))
}

/// Refuses the ascending `values` of a model Fock when two of them lie
/// within 100 ε n of the largest in magnitude: [`rotation`]'s test and its
/// adjoint's.
///
/// # Errors
/// [`rotation`]'s.
pub(super) fn check_gaps(values: &[f64]) -> Status {
    let n = values.len();
    let floor = 100.0 * f64::EPSILON * n as f64 * max_abs(values);
    if let Some(k) = (1..n).find(|&k| values[k] - values[k - 1] <= floor) {
        return Err(Error::numerical(format!(
            "caspt2 XMS: the model Fock's eigenvalues of rotated states {} and {k} are {:e} \
             and {:e}, within {floor:e}: degenerate, so the rotation is not defined",
            k - 1,
            values[k - 1],
            values[k]
        )));
    }
    Ok(())
}

/// Writes the rotated roots |Ĩ⟩ = Σ_J |J⟩ U_JI into `rotated` from the
/// `roots` vectors of `vectors`, on `gpu`'s stream by one gemm.
///
/// Each vector is `rows` long, side by side in any one layout; `u`
/// ([`rotation`]'s) goes up through `host` (at least `roots²` doubles)
/// into `u_dev`, and the upload's [`Pending`] is returned holding it; the
/// rest is enqueue-only.
///
/// # Errors
/// An enqueue's or the gemm's failure.
#[debug_requires(
    le!(1, roots) && eq!(u.len(), roots * roots)
        && le!(roots * roots, host.len()) && le!(roots * roots, u_dev.len()),
    "U is roots × roots, and its host and device ends hold it"
)]
#[debug_requires(
    eq!(vectors.len(), roots * rows) && eq!(rotated.len(), roots * rows),
    "roots vectors of rows, in and out"
)]
#[debug_requires(fits_i32!(roots.checked_mul(rows)), "the vectors within the BLAS's i32")]
pub fn rotate<'g, H>(
    gpu: &'g GpuResources,
    (roots, rows): (usize, usize),
    u: &[f64],
    mut host: H,
    u_dev: &mut impl DeviceSliceMut<f64>,
    vectors: &impl DeviceSlice<f64>,
    rotated: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'g, H>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let nn = roots * roots;
    host[..nn].copy_from_slice(u);
    let mut ud = part_mut(u_dev, 0, nn);
    let up = gpu.stream().upload(&mut ud, host)?;
    // Column-major, the vectors are `rows × n` and U's row-major `[J][I]`
    // is Uᵀ: C̃ = C U = C (Uᵀ)ᵀ.
    let (n, r) = (
        blas_extent("caspt2 xms: the roots", roots)?,
        blas_extent("caspt2 xms: a vector's rows", rows)?,
    );
    gpu.gemm(
        OP_N, OP_T, r, n, n, 1.0, vectors, r, &ud, n, 0.0, rotated, r,
    )?;
    Ok(up)
}

/// Returns the `(device, pinned)` doubles of scratch [`couplings`] takes
/// over `space` and `n_det` rows of `trans_rdm3`'s at `parity`.
///
/// `n_det` is a vector's determinants or over a RAS space its extended
/// space's, and `lwork` syevd's work at every order up to the largest
/// class basis. On the device: the pair's dm1, dm2 and dm3, the zeros and
/// δ the entries' unread fields point at, Sr's, Si's and Sir's one-body
/// rows in their fronts, and the most of `trans_rdm3`'s at a tile of one,
/// the rows' contraction and PC's walks
/// (`nevpt2::pc::class_energies_scratch` at [`Batch::Budget`]); pinned, δ
/// and PC's. Nothing at no active orbital.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::caspt2::{Space, couplings_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
/// let (device, pinned) = couplings_scratch(&space, 4, Parity::None, 64).unwrap();
/// // The pair's dm1 to dm3 at least.
/// assert!(device > 4 + 16 + 64 && pinned >= 4);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn couplings_scratch(
    space: &Space,
    n_det: usize,
    parity: Parity,
    lwork: usize,
) -> Result<(usize, usize)> {
    let c = space.counts;
    let a = c.act;
    if a == 0 {
        return Ok((0, 0));
    }
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let fronts: usize = ROWS.iter().map(|&k| front_len(k, &c)).sum();
    let (pc_device, pc_pinned) = pc::class_energies_scratch(&c, Batch::Budget, lwork)?;
    let work = (rdm3_scratch_len(a, n_det, 1, parity))
        .max(rows_scratch(Class::Sr, &c)?)
        .max(pc_device);
    let device = a2 + a4 + a6 + unread(&c) + a2 + fronts + work;
    Ok((device, a2.max(pc_pinned)))
}

/// The orders of the classes' eigensolves over `c`, whose largest syevd
/// work is [`couplings_scratch`]'s `lwork`.
pub(super) fn class_orders(c: &Counts) -> RangeInclusive<usize> {
    let sizes = CLASSES.iter().map(|&k| class::sizes(k, c).0);
    1..=sizes.max().unwrap_or(1)
}

/// The classes with one-body rows, PC's `h1e_v_*`.
const ROWS: [Class; 3] = [Class::Sr, Class::Si, Class::Sir];

/// The zeros an entry's unread fields point at, h1e, h2e, f3ca and f3ac:
/// the classes' front's and `n_act⁶`.
fn unread(c: &Counts) -> usize {
    zeros_len(c).max(c.act.pow(6))
}

/// Returns the coupling C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ of the rotated pair `vectors`
/// against J̃'s solve `solution`, class by class in [`CLASSES`]' order.
///
/// `vectors` is Ĩ then J̃, each `n_α n_β` in the full layout over `sets`,
/// or over a RAS space, whose tables `sets`' α copy carries, the space's
/// in block order, of `trans_rdm3`'s `parity`; `solution` is
/// [`solve`](super::solve())'s. It runs over `frame`, the one J̃ was
/// solved in: its MO blocks, F^I and canonical energies, its RDMs, Fock
/// and E0 not read (the module's "The couplings"). `scratch` and `host`
/// hold [`couplings_scratch`]'s doubles at syevd's work over the classes'
/// orders, which this queries on `gpu`; `info` and `host_info` one `i32`
/// each. Zero at no active orbital.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`couplings_scratch`]'s;
/// `trans_rdm3`'s; `nevpt2::qd::pc_effective_hamiltonian`'s, its walk's
/// with the ket's state in its context; an enqueue's or a read's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(vectors.0.len(), vectors.1.len()) && eq!(solution.classes.len(), CLASSES.len()),
    "two vectors of one length, the solve every class's"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the ket's frame, the pair's vectors, the ket's solve and the four tenants"
)]
#[track_caller]
pub fn couplings<H, I>(
    gpu: &GpuResources,
    frame: &Inputs<'_>,
    (sets, parity): ((&DeviceStringSet, &DeviceStringSet), Parity),
    vectors: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    solution: &Solution,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<[f64; 8]>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let space = frame.space;
    let c = space.counts;
    let a = c.act;
    if a == 0 {
        return Ok([0.0; 8]);
    }
    let lwork = syevd_lwork(class_orders(&c), |k| gpu.syevd_lwork(k))?;
    let n_det = vectors.0.len();
    // trans_rdm3's Φ rows: the vectors', or the extended space's.
    let rows = sets.0.dimensions().map_or(n_det, |[_, extended]| extended);
    let (device, pinned) = couplings_scratch(&space, rows, parity, lwork)?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < device || host_len < pinned {
        return Err(Error::config(format!(
            "caspt2 couplings: the scratch is {} doubles and the host end {host_len}, under the \
             {device} and {pinned} they take",
            scratch.len()
        )));
    }
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let (mut ji, mut rest) = split_at_mut(scratch, a2 + a4 + a6);
    let (mut zeros, mut rest) = split_at_mut(&mut rest, unread(&c));
    let (mut delta, mut rest) = split_at_mut(&mut rest, a2);
    let (mut sr, mut rest) = split_at_mut(&mut rest, front_len(Class::Sr, &c));
    let (mut si, mut rest) = split_at_mut(&mut rest, front_len(Class::Si, &c));
    let (mut sir, mut work) = split_at_mut(&mut rest, front_len(Class::Sir, &c));

    // ⟨J|E|I⟩, which C_IJ reads.
    let (vi, vj) = (part(vectors.0, 0, n_det), part(vectors.1, 0, n_det));
    {
        let (mut d1, mut rest) = split_at_mut(&mut ji, a2);
        let (mut d2, mut d3) = split_at_mut(&mut rest, a4);
        trans_rdm3(
            gpu,
            sets,
            (&vj, &vi),
            (parity, parity),
            (&mut d1, &mut d2, &mut d3),
            &mut work,
        )?;
    }
    let on = gpu.stream();
    on.zero(&mut zeros)?;
    let mut end = fb_mcscf::home(host, "caspt2 couplings'");
    for (k, to) in end[..a2].iter_mut().enumerate() {
        *to = f64::from(u8::from(k % (a + 1) == 0));
    }
    *host = Some(turn_read!(on.upload(&mut delta, end)?)?);
    for (class, front) in [
        (Class::Sr, &mut sr),
        (Class::Si, &mut si),
        (Class::Sir, &mut sir),
    ] {
        fill_rows(gpu, class, frame, front, &mut work)?;
    }

    // The entry over the ket's frame, and the ket.
    let tail = |class: Class| {
        let len = rows_len(class, &c);
        (front_len(class, &c) - len, len)
    };
    let ((r0, rn), (s0, sn), (q0, qn)) = (tail(Class::Sr), tail(Class::Si), tail(Class::Sir));
    let entry = EnergyInputs {
        h1e: part(&zeros, 0, a2),
        h2e: part(&zeros, 0, a4),
        h1e_v_sr: part(&sr, r0, rn),
        h1e_v_si: part(&si, s0, sn),
        h1e_v_sir: part(&sir, q0, qn),
        dm1: part(&ji, 0, a2),
        dm2: part(&ji, a2, a4),
        dm3: part(&ji, a2 + a4, a6),
        f3ca: part(&zeros, 0, a6),
        f3ac: part(&zeros, 0, a6),
        delta: part(&delta, 0, a2),
        e_core: &frame.canonical.e_core[space.frozen..],
        e_virt: &frame.canonical.e_virt,
    };
    // PC's call takes a pair with its transpose; both orders are this one
    // entry on this one ket, and the first is read.
    let ket = ket(solution, &c);
    let kets = [ket.clone(), ket];
    let out = pc_effective_hamiltonian(
        gpu,
        &c,
        &frame.blocks,
        &[None, Some(entry), Some(entry), None],
        &kets,
        Batch::Budget,
        0.0,
        host,
        host_info,
        &mut work,
        info,
    )
    .map_err(|e| e.with_context("caspt2 couplings"))?;
    let element = out[1]
        .as_ref()
        .ok_or_else(|| Error::config("caspt2 couplings: the pair's element is missing"))?;
    Ok(element.classes.each_ref().map(|k| k.energy))
}

/// The solve `solution` as PC's coupling reads a ket (the module's "The
/// couplings"): each class's U and its amplitudes as PC's g over PC's
/// per-tuple coordinates, `−x` for Sr, Si and Sir, and of a paired class
/// `−c⁻¹ T z`, c PC's weight (½ for Srs and Sij, 1 for Sijr and Srsi),
/// Srs's and Sij's each tuple's at its exchange partner's place, where
/// PC's walk holds it; a class with no mode kept one zero mode, whose
/// coupling is 0; Sijrs's nothing, its coupling ⟨I|J⟩ = 0 times its
/// energy.
#[expect(
    clippy::disallowed_macros,
    reason = "a class's ket, sized once, as ClassEnergy's g is"
)]
fn ket(solution: &Solution, c: &Counts) -> class_solve::ClassEnergies {
    let classes = std::array::from_fn(|k| {
        let s = &solution.classes[k];
        let class = s.class;
        let x = &solution.amplitudes[s.at..s.at + s.len];
        let (d, extent) = class::sizes(class, c);
        let (u, g) = match &s.paired {
            _ if class == Class::Sijrs => (Vec::new(), Vec::new()),
            _ if s.len == 0 => (vec![0.0; d], vec![0.0; class::tuples(class, c, extent)]),
            Some(pm) => {
                let plus = pm.pairs(0) * pm.lambda[0].len();
                let w = pm.to_tuples([&x[..plus], &x[plus..]]);
                let g = match class {
                    // T's tuples are the oracle's, and PC's walk holds
                    // Srs's and Sij's tuple (a, b) at its partner's place
                    // (`classes::paired`'s right-hand side): each tuple's
                    // modes go to its partner's.
                    Class::Srs | Class::Sij => {
                        let e = if class == Class::Srs { c.virt } else { c.core };
                        let m = pm.m;
                        (0..w.len())
                            .map(|k| {
                                let t = k / m;
                                -2.0 * w[((t % e) * e + t / e) * m + k % m]
                            })
                            .collect()
                    }
                    _ => w.iter().map(|w| -w).collect(),
                };
                (s.u.clone(), g)
            }
            None => (s.u.clone(), x.iter().map(|x| -x).collect()),
        };
        class_solve::ClassEnergy {
            energy: 0.0,
            dropped: 0,
            cut: 0.0,
            kept: 0.0,
            u,
            g,
        }
    });
    class_solve::ClassEnergies {
        classes,
        total: 0.0,
    }
}

/// H_eff and its eigenpairs (the module's "H_eff").
#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveHamiltonian {
    /// ⟨Ĩ|H|J̃⟩ = Uᵀ R U, `n²` row-major.
    pub reference: Vec<f64>,
    /// H_eff = ⟨Ĩ|H|J̃⟩ + ½ (C_IJ + C_JI), `n²` row-major, symmetric.
    pub heff: Vec<f64>,
    /// Its eigenvalues, ascending: the energies.
    pub energies: Vec<f64>,
    /// Its eigenvectors over the rotated states, `V[J n + K]` the
    /// component on |J̃⟩ of state K, each column signed as U's.
    pub vectors: Vec<f64>,
    /// The same states over the input roots, U V, as U is laid.
    pub original: Vec<f64>,
}

/// Builds the effective Hamiltonian H_eff of the rotated states and
/// returns it with its eigenpairs, on the host.
///
/// It is built from `reference` R = ⟨I|H|J⟩ over the input roots (diag(E)
/// over CASSCF or CASCI roots), [`rotation`]'s `u` and `couplings` C, `n²`
/// row-major: C_IJ off the diagonal ([`couplings`]' sums) and each rotated
/// state's [`Solution::e2`] on it. The eigensolve is `nevpt2::qd::heff`'s.
///
/// ```
/// use fb_mrpt::caspt2::effective_hamiltonian;
///
/// // One root: H_eff is E + E2, its vector 1.
/// let one = effective_hamiltonian(&[-76.2], &[1.0], &[-0.15]);
/// assert_eq!((one.energies[0], one.vectors[0], one.original[0]), (-76.2 + -0.15, 1.0, 1.0));
/// ```
#[debug_requires(
    le!(1, u.len()) && eq!(u.len().isqrt().pow(2), u.len())
        && eq!(reference.len(), u.len()) && eq!(couplings.len(), u.len()),
    "R, U and C are n × n"
)]
#[must_use]
pub fn effective_hamiltonian(
    reference: &[f64],
    u: &[f64],
    couplings: &[f64],
) -> EffectiveHamiltonian {
    let n = u.len().isqrt();
    let product = |a: &dyn Fn(usize, usize) -> f64, b: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..n * n)
            .map(|ij| (0..n).map(|k| a(ij / n, k) * b(k, ij % n)).sum())
            .collect()
    };
    let ru = product(&|i, k| reference[i * n + k], &|k, j| u[k * n + j]);
    let h_ref = product(&|i, k| u[k * n + i], &|k, j| ru[k * n + j]);
    let symmetric = |m: &[f64], i: usize, j: usize| 0.5 * (m[i * n + j] + m[j * n + i]);
    let reference: Vec<f64> = (0..n * n)
        .map(|ij| symmetric(&h_ref, ij / n, ij % n))
        .collect();
    let heff: Vec<f64> = (0..n * n)
        .map(|ij| reference[ij] + symmetric(couplings, ij / n, ij % n))
        .collect();
    let zero: Vec<f64> = (0..n).map(|_| 0.0).collect();
    let (energies, columns) = heff_eigen(&zero, &heff);
    let vectors: Vec<f64> = (0..n * n)
        .map(|jk| columns[(jk % n) * n + jk / n])
        .collect();
    let original = product(&|j, l| u[j * n + l], &|l, k| vectors[l * n + k]);
    EffectiveHamiltonian {
        reference,
        heff,
        energies,
        vectors,
        original,
    }
}

#[cfg(test)]
#[expect(clippy::float_cmp, reason = "a test module")]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{effective_hamiltonian, rotation};

    #[test]
    fn heff_is_symmetrized_and_its_vectors_follow_u() {
        // R diagonal, U a turn by 0.4, C unsymmetric with E2 on its
        // diagonal.
        let (c, s) = (0.4_f64.cos(), 0.4_f64.sin());
        let u = [c, -s, s, c];
        let r = [-76.0, 0.0, 0.0, -75.7];
        let couplings = [-0.11, 0.02, 0.006, -0.10];
        let got = effective_hamiltonian(&r, &u, &couplings);
        let h_ref = [
            c * c * r[0] + s * s * r[3],
            c * s * (r[3] - r[0]),
            c * s * (r[3] - r[0]),
            s * s * r[0] + c * c * r[3],
        ];
        for ij in 0..4 {
            let (i, j) = (ij / 2, ij % 2);
            let want = h_ref[ij] + 0.5 * (couplings[ij] + couplings[j * 2 + i]);
            assert!((got.heff[ij] - want).abs() < 1e-13, "H_eff[{i}, {j}]");
            assert_eq!(got.heff[ij], got.heff[j * 2 + i], "H_eff is symmetric");
        }
        assert!(got.energies[0] < got.energies[1]);
        for k in 0..2 {
            let v = [got.vectors[k], got.vectors[2 + k]];
            let hv = [
                got.heff[0] * v[0] + got.heff[1] * v[1],
                got.heff[2] * v[0] + got.heff[3] * v[1],
            ];
            for j in 0..2 {
                assert!((hv[j] - got.energies[k] * v[j]).abs() < 1e-12, "H v = E v");
                let o: f64 = (0..2).map(|l| u[j * 2 + l] * v[l]).sum();
                assert!((got.original[j * 2 + k] - o).abs() < 1e-15, "U V");
            }
            assert!(
                v[0].abs().max(v[1].abs()) == v[0].max(v[1]),
                "signed as U's"
            );
        }
    }

    /// `Q diag(values) Qᵀ`, row-major, Q a fixed rotation of three
    /// angles.
    fn built(values: [f64; 3]) -> Vec<f64> {
        let (c1, s1) = (0.3_f64.cos(), 0.3_f64.sin());
        let (c2, s2) = (1.1_f64.cos(), 1.1_f64.sin());
        let (c3, s3) = (0.7_f64.cos(), 0.7_f64.sin());
        let r1 = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]];
        let r2 = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]];
        let r3 = [[c3, 0.0, -s3], [0.0, 1.0, 0.0], [s3, 0.0, c3]];
        let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            o
        };
        let q = mul(mul(r1, r2), r3);
        (0..9)
            .map(|ij| {
                let (i, j) = (ij / 3, ij % 3);
                (0..3).map(|k| q[i][k] * values[k] * q[j][k]).sum()
            })
            .collect()
    }

    #[test]
    fn a_degenerate_pair_is_refused() {
        let refused = rotation(&built([-5.2, -5.2, -5.0]), 3).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Numerical);
        assert!(
            refused.message.contains("rotated states 0 and 1"),
            "{}",
            refused.message
        );
        let (values, u) = rotation(&built([-5.2, -5.1, -5.0]), 3).unwrap();
        assert!((values[0] + 5.2).abs() < 1e-14 && (values[2] + 5.0).abs() < 1e-14);
        for i in 0..3 {
            let column: Vec<f64> = (0..3).map(|j| u[j * 3 + i]).collect();
            let big = column
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            assert!(big > 0.0, "column {i} signed by its largest: {column:?}");
        }
    }
}
