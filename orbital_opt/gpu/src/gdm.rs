//! Geometric direct minimisation (Van Voorhis and Head-Gordon, Mol. Phys. 100, 1713 (2002))
//! of the closed-shell energy.
//!
//! `[scf] algorithm = "gdm"` from the guess's Roothaan step, or `"diis+gdm"` after a DIIS phase
//! (`fb-scf`'s crate doc's "`[scf] algorithm`").
//!
//! **The variables** are the occupied-virtual rotation κ, `n_vir × n_occ`,
//! about the reference orbitals `C_ref`: `C = C_ref exp(K)`,
//! `K = [[0, −κᵀ], [κ, 0]]` in the reference's (occupied, virtual)
//! blocks, formed exactly by `rotate` from one `n_occ` eigensolve. The
//! energy's gradient in κ at κ = 0 is `4 F_ai`, `F_ai = C_vᵀ F C_o` of the
//! turn's own Fock build.
//!
//! **The reference is pseudo-canonical**: each turn diagonalises `F_oo`
//! and `F_vv` of its orbitals (`pseudo_canonical`), and an accepted
//! turn's orbitals so rotated become the next reference, κ = 0 about it.
//! The rotation is within the occupied and within the virtual space, so
//! the density and the energy are unchanged, and the L-BFGS initial
//! inverse Hessian is the diagonal `1 / 4(ε_a − ε_i)` of those orbitals
//! ([`preconditioner`]), a pair at or under [`DENOMINATOR_FLOOR`], the
//! CPHF's pair floor, given 0: the recipes' inverse square root's floor,
//! which a pair of an aufbau reference never reaches.
//!
//! **The history is moved with the frame.** A vector of κ's space at the
//! reference, carried along the geodesic `C_ref exp(tK)`, keeps its
//! coordinates in the moving orbitals: the geodesic is a one-parameter
//! group acting on the whole frame, so it transports the frame's tangent
//! vectors, the paper's parallel transport, with no change to their
//! entries. The new reference then differs from the transported frame by
//! the pseudo-canonical rotations `U_o` and `U_v` alone, so each history
//! vector `X` becomes `U_vᵀ X U_o` (`transport`): the last step, the last
//! gradient and the `HISTORY` pairs, on gpu0, every turn, from the
//! reference's ring into the trial's, which gains the trial's pair and
//! becomes the reference's when the turn is accepted.
//!
//! **The line search** is backtracking on the energy `½ tr D (H + F)`: a
//! trial whose energy rises above its reference's by more than the J/K
//! call's rounding ([`rise_bar`]) is rejected, and the step shortened by
//! the quadratic through the reference's energy and slope and the trial's
//! energy, at least a tenth and at most half of it ([`shortened`]); each
//! trial is one J/K call. A step's largest rotation, κ's largest singular
//! value, is at most [`MAX_ROTATION`]. After [`MAX_BACKTRACKS`] rejections
//! the history is dropped and the step is the preconditioned gradient's;
//! after as many more, the loop fails.
//!
//! **One host read a turn, and no upload**: the turn's energy and
//! residual norm, the eigensolves' flags, the pseudo-canonical gradient
//! and orbital energies, and the trial's ring, every copy joined. The
//! history lives on gpu0. The line search's decision, the L-BFGS two-loop
//! recursion's coefficients and the cap are found on the host over the
//! read copies; gpu0 then forms the step from its own vectors, each
//! coefficient a host scalar of a BLAS call, and the preconditioner from
//! its own orbital energies, so nothing goes back up.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, blas_extent, part, part_mut};
use fb_core_gpu::turn_read;
use serde::Deserialize;

use crate::{DENOMINATOR_FLOOR, GPU0, LEFT, OP_N, OP_T, RIGHT};

/// `[scf] algorithm`: what moves the orbitals from one Fock build to the
/// next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum Algorithm {
    /// `"diis"`: the Roothaan step on the DIIS extrapolation, every turn.
    #[default]
    #[serde(rename = "diis")]
    Diis,
    /// `"gdm"`: one Roothaan step on the guess's Fock matrix, then GDM.
    /// RHF only, fp64 only.
    #[serde(rename = "gdm")]
    Gdm,
    /// `"diis+gdm"`: DIIS until the residual is under `[scf]
    /// switch_below` or for `[scf] max_diis_iterations` turns, then GDM,
    /// never back. RHF only.
    #[serde(rename = "diis+gdm")]
    DiisGdm,
    /// `"trah"`: one Roothaan step on the guess's Fock matrix, then the
    /// trust-region augmented Hessian (the module `trah`). RHF only, fp64
    /// only.
    #[serde(rename = "trah")]
    Trah,
    /// `"diis+trah"`: DIIS until `[scf] switch_below` or `[scf]
    /// max_diis_iterations`, as `"diis+gdm"`, then TRAH, never back. RHF
    /// only.
    #[serde(rename = "diis+trah")]
    DiisTrah,
}

impl Algorithm {
    /// Whether a direct minimisation, GDM or TRAH, takes over the loop at
    /// some turn: both rotate the orbitals by GDM's rotation.
    #[must_use]
    pub fn minimises(self) -> bool {
        self != Self::Diis
    }

    /// Whether the minimisation is TRAH's.
    #[must_use]
    pub fn trah(self) -> bool {
        matches!(self, Self::Trah | Self::DiisTrah)
    }
}

/// The L-BFGS pairs kept: a constant, not a key.
pub(crate) const HISTORY: usize = 8;

/// A step's largest rotation, radians: κ's largest singular value.
pub const MAX_ROTATION: f64 = 0.5;

/// The rejected trials, with and then without the history, before the
/// line search gives up.
pub const MAX_BACKTRACKS: usize = 8;

/// The rotation's series: `cos √λ`, `sin √λ / √λ` and `(cos √λ − 1) / λ`
/// of κᵀκ's eigenvalues, each to `λ^ORDER`. At [`MAX_ROTATION`], λ ≤ 0.25,
/// and the first term dropped, `λ^11 / 22!`, is under 1e-27; the series
/// stays under 1e-16 to σ = 1.5, three times the cap, so a power
/// iteration's underestimate of σ costs nothing.
const ORDER: usize = 10;

/// The slots of the history ring, each `n_vir × n_occ`: the trial's step,
/// the reference's gradient, then the `HISTORY` steps and the `HISTORY`
/// gradient differences.
const SLOTS: usize = 2 + 2 * HISTORY;

/// A rise of an accepted trial's energy over its reference's, hartree.
///
/// The J/K call's rounding of an energy `energy` at `n` AOs, `√N ε |E|` over the `N = n²` terms of
/// `tr D (H + F)`. A trial under it is no higher than its reference to the energy's rounding.
#[must_use]
pub fn rise_bar(n: usize, energy: f64) -> f64 {
    n as f64 * f64::EPSILON * energy.abs()
}

/// The factor a rejected step is shortened by, between a tenth and a half.
///
/// The minimum of the quadratic `E(t) = E_ref + slope t + (rise − slope) t²` through the
/// reference's energy and slope `slope` (`g·κ`, negative) and the trial's rise `rise` at t = 1.
#[must_use]
pub fn shortened(rise: f64, slope: f64) -> f64 {
    let t = -slope / (2.0 * (rise - slope));
    if t.is_finite() {
        t.clamp(0.1, 0.5)
    } else {
        0.5
    }
}

/// GDM's constants on the host: `n` ones, the series' broadcast and the
/// preconditioner's rank-one terms, then the rotation's series, `(ORDER + 1) × 3` column-major: `cos √λ`'s
/// `(−1)^k / (2k)!`, `sin √λ / √λ`'s `(−1)^k / (2k + 1)!` and
/// `(cos √λ − 1) / λ`'s `(−1)^(k+1) / (2k + 2)!`.
fn constants(n: usize, into: &mut [f64]) {
    let (ones, series) = into.split_at_mut(n);
    ones.fill(1.0);
    // 1/m! for m = 0..=2·ORDER + 2.
    let mut inverse = [0.0; 2 * ORDER + 3];
    inverse[0] = 1.0;
    for m in 1..inverse.len() {
        inverse[m] = inverse[m - 1] / m as f64;
    }
    for k in 0..=ORDER {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        series[k] = sign * inverse[2 * k];
        series[ORDER + 1 + k] = sign * inverse[2 * k + 1];
        series[2 * (ORDER + 1) + k] = -sign * inverse[2 * k + 2];
    }
}

/// The rotation's scratch: κᵀκ and then its eigenvectors V (`n_occ²`),
/// its eigenvalues λ, the constants ([`constants`]), the series' two
/// `n_occ × 3` turns, the three `n_occ²` matrix functions and one
/// `n_occ²` product, κ times the sine's (`n_vir × n_occ`), two `n × n_occ`
/// products, syevd's work buffer and flag.
pub(crate) struct Rotation<'a, B, I> {
    pub(crate) gram: &'a mut B,
    pub(crate) lambda: &'a mut B,
    pub(crate) constants: &'a B,
    pub(crate) values: [&'a mut B; 2],
    pub(crate) functions: [&'a mut B; 3],
    pub(crate) scaled: &'a mut B,
    pub(crate) kb: &'a mut B,
    pub(crate) w: [&'a mut B; 2],
    pub(crate) work: &'a mut B,
    pub(crate) info: &'a mut I,
}

/// `C = C_ref exp(K)`, `K = [[0, −κᵀ], [κ, 0]]`, `c_ref` and `c` `n × n`
/// column-major, their first `o` columns occupied, κ `(n − o) × o`, on
/// the GPU's stream. With `κᵀκ = V Λ Vᵀ` (one `o` syevd) and the three
/// matrix functions `cos √(κᵀκ)`, `sin √(κᵀκ) / √(κᵀκ)` and
/// `(cos √(κᵀκ) − 1) / κᵀκ`, each `V f(Λ) Vᵀ` by [`ORDER`]'s series in λ
/// (entire, so Σ → 0 needs no case):
/// `C_o = C_ref,o cos + C_ref,v κ sinc` and
/// `C_v = C_ref,v + (C_ref,v κ (cos − 1)/κᵀκ − C_ref,o sinc) κᵀ`.
#[expect(
    clippy::too_many_lines,
    reason = "one rotation: κᵀκ's eigensolve and its series through the same slots, each spent by the next"
)]
pub(crate) fn rotate<B, I>(
    gpu: &GpuResources,
    (n, o): (usize, usize),
    c_ref: &impl DeviceSlice<f64>,
    kappa: &impl DeviceSlice<f64>,
    r: Rotation<'_, B, I>,
    c: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    B: DeviceSliceMut<f64>,
    I: DeviceSliceMut<i32>,
{
    let v = n - o;
    // In range: the layout refused an n² past i32.
    let (ni, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let terms = blas_extent("ORDER + 1", ORDER + 1)?;
    let (no, nv) = (n * o, n * v);
    let Rotation {
        gram,
        lambda,
        constants,
        values,
        mut functions,
        scaled,
        kb,
        w: [w1, w2],
        work,
        info,
    } = r;
    gpu.gemm(
        OP_T, OP_N, oi, oi, vi, 1.0, kappa, vi, kappa, vi, 0.0, gram, oi,
    )?;
    gpu.syevd(o, gram, lambda, work, info)?;
    // The three series at once by Horner, over the `o × 3` turns:
    // f ← diag(λ) f + 1 c_kᵀ, from c_ORDER down.
    let ones = part(constants, 0, o);
    let row = |k: usize| part(constants, n + k, 2 * (ORDER + 1) + 1);
    let [mut f, mut next] = values;
    gpu.gemm(
        OP_N,
        OP_N,
        oi,
        3,
        1,
        1.0,
        &ones,
        oi,
        &row(ORDER),
        terms,
        0.0,
        f,
        oi,
    )?;
    for k in (0..ORDER).rev() {
        gpu.dgmm(LEFT, oi, 3, &*f, oi, &*lambda, next, oi)?;
        gpu.gemm(
            OP_N,
            OP_N,
            oi,
            3,
            1,
            1.0,
            &ones,
            oi,
            &row(k),
            terms,
            1.0,
            next,
            oi,
        )?;
        std::mem::swap(&mut f, &mut next);
    }
    // Each function V f(Λ) Vᵀ.
    for (j, into) in functions.iter_mut().enumerate() {
        gpu.dgmm(RIGHT, oi, oi, &*gram, oi, &part(&*f, j * o, o), scaled, oi)?;
        gpu.gemm(
            OP_N, OP_T, oi, oi, oi, 1.0, &*scaled, oi, &*gram, oi, 0.0, *into, oi,
        )?;
    }
    let [cos, sinc, rest] = functions;
    let (c_o, c_v) = (part(c_ref, 0, no), part(c_ref, no, nv));
    // C_o = C_ref,o cos + C_ref,v (κ sinc).
    gpu.gemm(
        OP_N, OP_N, vi, oi, oi, 1.0, kappa, vi, &*sinc, oi, 0.0, kb, vi,
    )?;
    let mut occupied = part_mut(c, 0, no);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        oi,
        1.0,
        &c_o,
        ni,
        &*cos,
        oi,
        0.0,
        &mut occupied,
        ni,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        vi,
        1.0,
        &c_v,
        ni,
        &*kb,
        vi,
        1.0,
        &mut occupied,
        ni,
    )?;
    // C_v = C_ref,v + ((C_ref,v κ) rest − C_ref,o sinc) κᵀ.
    gpu.gemm(
        OP_N, OP_N, ni, oi, vi, 1.0, &c_v, ni, kappa, vi, 0.0, w1, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, 1.0, &*w1, ni, &*rest, oi, 0.0, w2, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, -1.0, &c_o, ni, &*sinc, oi, 1.0, w2, ni,
    )?;
    let mut virtual_ = part_mut(c, no, nv);
    gpu.stream().copy_device(&mut virtual_, &c_v)?;
    gpu.gemm(
        OP_N,
        OP_T,
        ni,
        vi,
        oi,
        1.0,
        &*w2,
        ni,
        kappa,
        vi,
        1.0,
        &mut virtual_,
        ni,
    )
}

/// The pseudo-canonical scratch: `F C` (`n²`), `U_o` (`n_occ²`), `U_v`
/// (`n_vir²`), the orbital energies (`n`, occupied then virtual), the
/// gradient's `F_ai` (`n_vir × n_occ`) and one product of its shape, the
/// rotated orbitals (`n²`), syevd's work buffer and its two flags, `o`'s
/// and `v`'s.
pub(crate) struct Canonical<'a, B, I> {
    pub(crate) fc: &'a mut B,
    pub(crate) u_o: &'a mut B,
    pub(crate) u_v: &'a mut B,
    pub(crate) epsilon: &'a mut B,
    pub(crate) gradient: &'a mut B,
    pub(crate) product: &'a mut B,
    pub(crate) c_pc: &'a mut B,
    pub(crate) work: &'a mut B,
    pub(crate) info: &'a mut I,
}

/// The orbitals `c` (`n × n`, `o` occupied) at the Fock matrix `f`, made
/// pseudo-canonical on the GPU's stream: `F_oo = C_oᵀ F C_o = U_o ε_o
/// U_oᵀ` and `F_vv` likewise, the orbitals `[C_o U_o, C_v U_v]` into
/// `c_pc` and the gradient's `U_vᵀ (C_vᵀ F C_o) U_o` into `gradient`, the
/// energy's derivative in κ at κ = 0 over 4.
pub(crate) fn pseudo_canonical<B, I>(
    gpu: &GpuResources,
    (n, o): (usize, usize),
    f: &impl DeviceSlice<f64>,
    c: &impl DeviceSlice<f64>,
    p: Canonical<'_, B, I>,
) -> Status
where
    B: DeviceSliceMut<f64>,
    I: DeviceSliceMut<i32>,
{
    let v = n - o;
    // In range: the layout refused an n² past i32.
    let (ni, oi, vi) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );
    let (no, nv) = (n * o, n * v);
    let Canonical {
        fc,
        u_o,
        u_v,
        epsilon,
        gradient,
        product,
        c_pc,
        work,
        info,
    } = p;
    let (c_o, c_v) = (part(c, 0, no), part(c, no, nv));
    gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, f, ni, c, ni, 0.0, fc, ni)?;
    let (fc_o, fc_v) = (part(&*fc, 0, no), part(&*fc, no, nv));
    gpu.gemm(
        OP_T, OP_N, oi, oi, ni, 1.0, &c_o, ni, &fc_o, ni, 0.0, u_o, oi,
    )?;
    gpu.gemm(
        OP_T, OP_N, vi, vi, ni, 1.0, &c_v, ni, &fc_v, ni, 0.0, u_v, vi,
    )?;
    gpu.gemm(
        OP_T, OP_N, vi, oi, ni, 1.0, &c_v, ni, &fc_o, ni, 0.0, product, vi,
    )?;
    gpu.syevd(
        o,
        u_o,
        &mut part_mut(epsilon, 0, o),
        work,
        &mut part_mut(info, 0, 1),
    )?;
    gpu.syevd(
        v,
        u_v,
        &mut part_mut(epsilon, o, v),
        work,
        &mut part_mut(info, 1, 1),
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        oi,
        oi,
        1.0,
        &c_o,
        ni,
        &*u_o,
        oi,
        0.0,
        &mut part_mut(c_pc, 0, no),
        ni,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        vi,
        vi,
        1.0,
        &c_v,
        ni,
        &*u_v,
        vi,
        0.0,
        &mut part_mut(c_pc, no, nv),
        ni,
    )?;
    // U_vᵀ F_ai U_o, through F C's head.
    let mut half = part_mut(fc, 0, v * o);
    gpu.gemm(
        OP_T, OP_N, vi, oi, vi, 1.0, &*u_v, vi, &*product, vi, 0.0, &mut half, vi,
    )?;
    gpu.gemm(
        OP_N, OP_N, vi, oi, oi, 1.0, &half, vi, &*u_o, oi, 0.0, gradient, vi,
    )
}

/// Each of the `b` `v × o` matrices `X_j` of `from`, side by side, to
/// `U_vᵀ X_j U_o` into `into`, through `product`, as long, on the GPU's
/// stream: the history carried into the pseudo-canonical frame (the
/// module doc's "The history is moved with the frame").
pub(crate) fn transport(
    gpu: &GpuResources,
    (v, o, b): (usize, usize, usize),
    (u_v, u_o): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (from, into): (&impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
    product: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (vi, oi, bi) = (
        blas_extent("v", v)?,
        blas_extent("o", o)?,
        blas_extent("b", b)?,
    );
    let columns = blas_extent("o * b", o * b)?;
    let vo = i64::try_from(v * o)
        .map_err(|_| Error::unsupported(format!("{v} × {o} rotations are past an i64")))?;
    // Not `fb_recipes::congruence_strided`, which takes `X_j U_o` first.
    gpu.gemm(
        OP_T, OP_N, vi, columns, vi, 1.0, u_v, vi, from, vi, 0.0, product, vi,
    )?;
    gpu.gemm_strided_batched(
        OP_N, OP_N, vi, oi, oi, 1.0, &*product, vi, vo, u_o, oi, 0, 0.0, into, vi, vo, bi,
    )
}

/// The L-BFGS initial inverse Hessian's diagonal into `into`, `v × o`, from
/// the orbital energies `epsilon` (occupied, then virtual) on the GPU's stream.
///
/// `ε_a − ε_i` by two rank-one gemms against the ones of `constants`' head, then `1 / 4(ε_a − ε_i)`
/// as the square of the recipes' inverse square root, 0 at a pair at or under
/// [`DENOMINATOR_FLOOR`], through `product`, as long.
///
/// # Errors
/// `Unsupported` for `v × o` past the BLAS's i32, and an enqueue's failure.
pub fn preconditioner(
    gpu: &GpuResources,
    (v, o): (usize, usize),
    (epsilon, constants): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
    product: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: the layout refused a ring past i32.
    let (vi, oi, voi) = (
        blas_extent("v", v)?,
        blas_extent("o", o)?,
        blas_extent("v * o", v * o)?,
    );
    let (e_o, e_v) = (part(epsilon, 0, o), part(epsilon, o, v));
    let (ones_o, ones_v) = (part(constants, 0, o), part(constants, 0, v));
    gpu.gemm(
        OP_N, OP_T, vi, oi, 1, 1.0, &e_v, vi, &ones_o, oi, 0.0, into, vi,
    )?;
    gpu.gemm(
        OP_N, OP_T, vi, oi, 1, -1.0, &ones_v, vi, &e_o, oi, 1.0, into, vi,
    )?;
    fb_recipes::inverse_sqrt(gpu, into, DENOMINATOR_FLOOR)?;
    gpu.dgmm(LEFT, voi, 1, &*into, voi, &*into, product, voi)?;
    gpu.geam(
        OP_N, OP_N, voi, 1, 0.25, &*product, voi, 0.0, &*product, voi, into, voi,
    )
}

/// GDM's tenants of the loop's layout.
///
/// On gpu0 the reference and the trial's pseudo-canonical orbitals, the rotations and orbital
/// energies, the gradient and its product, the two history rings (the reference's and the trial's)
/// and their product, the preconditioner, the rotation's scratch (`Rotation`) and the three syevd
/// flags; pinned, the history's host copies (the reference's and the trial's), the gradient, the
/// orbital energies and the reference's, a power iteration's two vectors and the constants.
pub struct GdmSpans {
    c_ref: Span<f64>,
    c_pc: Span<f64>,
    u_o: Span<f64>,
    u_v: Span<f64>,
    epsilon: Span<f64>,
    gradient: Span<f64>,
    product: Span<f64>,
    rings: [Span<f64>; 2],
    ring_product: Span<f64>,
    precondition: Span<f64>,
    gram: Span<f64>,
    lambda: Span<f64>,
    constants: Span<f64>,
    values: [Span<f64>; 2],
    functions: [Span<f64>; 3],
    scaled: Span<f64>,
    info: Span<i32>,
    host: GdmHost,
}

/// GDM's pinned spans ([`GdmSpans`]).
pub struct GdmHost {
    ring: Span<f64>,
    moved: Span<f64>,
    gradient: Span<f64>,
    epsilon: Span<f64>,
    epsilon_ref: Span<f64>,
    vectors: Span<f64>,
    constants: Span<f64>,
    info: Span<i32>,
}

impl GdmSpans {
    /// GDM's spans at `n` AOs and `o` occupied orbitals, after the loop's
    /// in `dev` and `pin`.
    ///
    /// # Errors
    /// `Unsupported` for no virtual or no occupied orbital, and for a
    /// history ring past the BLAS's i32.
    pub fn new(dev: &mut Layout, pin: &mut Layout, n: usize, o: usize) -> Result<Self> {
        let v = n.saturating_sub(o);
        if o == 0 || v == 0 {
            return Err(Error::unsupported(format!(
                "scf: GDM rotates occupied into virtual orbitals, and {o} of {n} are occupied"
            )));
        }
        let vo = v * o;
        if (SLOTS * vo)
            .checked_mul(1)
            .and_then(|e| i32::try_from(e).ok())
            .is_none()
        {
            return Err(Error::unsupported(format!(
                "scf: GDM's history of {SLOTS} n_vir × n_occ matrices is past the BLAS's i32"
            )));
        }
        let (n2, o2) = (n * n, o * o);
        let constants = n + 3 * (ORDER + 1);
        Ok(Self {
            c_ref: dev.span(n2),
            c_pc: dev.span(n2),
            u_o: dev.span(o2),
            u_v: dev.span(v * v),
            epsilon: dev.span(n),
            gradient: dev.span(vo),
            product: dev.span(vo),
            rings: [dev.span(SLOTS * vo), dev.span(SLOTS * vo)],
            ring_product: dev.span(SLOTS * vo),
            precondition: dev.span(vo),
            gram: dev.span(o2),
            lambda: dev.span(o),
            constants: dev.span(constants),
            values: [dev.span(3 * o), dev.span(3 * o)],
            functions: [dev.span(o2), dev.span(o2), dev.span(o2)],
            scaled: dev.span(o2),
            info: dev.span(3),
            host: GdmHost {
                ring: pin.span(SLOTS * vo),
                moved: pin.span(SLOTS * vo),
                gradient: pin.span(vo),
                epsilon: pin.span(n),
                epsilon_ref: pin.span(n),
                vectors: pin.span(n),
                constants: pin.span(constants),
                info: pin.span(3),
            },
        })
    }

    /// The device tenants, carved from `scratch`.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> (GdmTenants<'a>, GdmHost) {
        let dev = |span| scratch.device(GPU0, span);
        let [r0, r1] = self.rings;
        let [v0, v1] = self.values;
        let [f0, f1, f2] = self.functions;
        (
            GdmTenants {
                c_ref: dev(self.c_ref),
                c_pc: dev(self.c_pc),
                u_o: dev(self.u_o),
                u_v: dev(self.u_v),
                epsilon: dev(self.epsilon),
                gradient: dev(self.gradient),
                product: dev(self.product),
                rings: [dev(r0), dev(r1)],
                ring_product: dev(self.ring_product),
                precondition: dev(self.precondition),
                gram: dev(self.gram),
                lambda: dev(self.lambda),
                constants: dev(self.constants),
                values: [dev(v0), dev(v1)],
                functions: [dev(f0), dev(f1), dev(f2)],
                scaled: dev(self.scaled),
                info: scratch.device(GPU0, self.info),
            },
            self.host,
        )
    }
}

impl<'a> GdmTenants<'a> {
    /// `C = C_ref exp(t K(x))` into `c` on `gpu`'s stream, at `n` AOs and
    /// `o` occupied orbitals: κ = `t x` into the gradient's tenant, then
    /// `rotate` with GDM's rotation scratch, `w` two `n × n_occ`
    /// products and syevd's `work`; the rotation's flag in the first of
    /// [`GdmTenants::info`]. The step `[scf] follow_instability` takes
    /// along an eigenvector `x` of the orbital Hessian.
    ///
    /// # Errors
    /// An enqueue's failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "the rotation's inputs, each its own"
    )]
    pub fn rotate_along(
        &mut self,
        gpu: &GpuResources,
        (n, o): (usize, usize),
        (t, x): (f64, &impl DeviceSlice<f64>),
        c_ref: &impl DeviceSlice<f64>,
        w: [&mut DeviceScratch<'a, f64>; 2],
        work: &mut DeviceScratch<'a, f64>,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let vo = (n - o) * o;
        // In range: the layout refused a ring past i32.
        let voi = blas_extent("vo", vo)?;
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            t,
            &part(x, 0, vo),
            voi,
            0.0,
            &part(x, 0, vo),
            voi,
            &mut self.gradient,
            voi,
        )?;
        let [v0, v1] = &mut self.values;
        let [f0, f1, f2] = &mut self.functions;
        let [w1, w2] = w;
        rotate(
            gpu,
            (n, o),
            c_ref,
            &self.gradient,
            Rotation {
                gram: &mut self.gram,
                lambda: &mut self.lambda,
                constants: &self.constants,
                values: [v0, v1],
                functions: [f0, f1, f2],
                scaled: &mut self.scaled,
                kb: &mut self.product,
                w: [w1, w2],
                work,
                info: &mut part_mut(&mut self.info, 0, 1),
            },
            c,
        )
    }

    /// The three syevd flags: the rotation's, then F's occupied and
    /// virtual blocks'.
    pub fn info(&self) -> &DeviceScratch<'a, i32> {
        &self.info
    }

    /// The orbitals `c` at the Fock matrix `f` made pseudo-canonical into
    /// the tenants on `gpu`'s stream (`pseudo_canonical`, through `fc`,
    /// `n × n`, and syevd's `work`): the orbitals, their energies and the
    /// gradient's `F_ai` ([`GdmTenants::frame`]), the flags the second and
    /// third of [`GdmTenants::info`].
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn canonical(
        &mut self,
        gpu: &GpuResources,
        (n, o): (usize, usize),
        (f, c): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        fc: &mut DeviceScratch<'a, f64>,
        work: &mut DeviceScratch<'a, f64>,
    ) -> Status {
        pseudo_canonical(
            gpu,
            (n, o),
            f,
            c,
            Canonical {
                fc,
                u_o: &mut self.u_o,
                u_v: &mut self.u_v,
                epsilon: &mut self.epsilon,
                gradient: &mut self.gradient,
                product: &mut self.product,
                c_pc: &mut self.c_pc,
                work,
                info: &mut part_mut(&mut self.info, 1, 2),
            },
        )
    }

    /// The last [`GdmTenants::canonical`]'s pseudo-canonical orbitals
    /// (`n²`), their energies (`n`, occupied then virtual) and the
    /// gradient's `F_ai` (`n_vir × n_occ`), and the constants, whose head
    /// is `n` ones ([`preconditioner`] reads them).
    pub fn frame(
        &self,
    ) -> (
        &DeviceScratch<'a, f64>,
        &DeviceScratch<'a, f64>,
        &DeviceScratch<'a, f64>,
        &DeviceScratch<'a, f64>,
    ) {
        (&self.c_pc, &self.epsilon, &self.gradient, &self.constants)
    }
}

/// GDM's device tenants on gpu0 ([`GdmSpans`]).
pub struct GdmTenants<'a> {
    c_ref: DeviceScratch<'a, f64>,
    c_pc: DeviceScratch<'a, f64>,
    u_o: DeviceScratch<'a, f64>,
    u_v: DeviceScratch<'a, f64>,
    epsilon: DeviceScratch<'a, f64>,
    gradient: DeviceScratch<'a, f64>,
    product: DeviceScratch<'a, f64>,
    rings: [DeviceScratch<'a, f64>; 2],
    ring_product: DeviceScratch<'a, f64>,
    precondition: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    lambda: DeviceScratch<'a, f64>,
    constants: DeviceScratch<'a, f64>,
    values: [DeviceScratch<'a, f64>; 2],
    functions: [DeviceScratch<'a, f64>; 3],
    scaled: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
}

/// The minimisation's host side: its pinned ends and the line search's state.
///
/// The history's authoritative copy is gpu0's: ring `current` the reference's, the other the
/// trial's, carried into its frame with its new pair; the host's copies are read with the turn and
/// drive the coefficients of the step, which gpu0 forms from its own vectors.
pub struct Minimiser<'p> {
    n: usize,
    o: usize,
    /// The reference's ring on gpu0, 0 or 1.
    current: usize,
    /// The host's copy of the reference's ring: the trial's step, the
    /// reference's gradient, the steps and the gradient differences.
    ring: PinnedScratch<'p, f64>,
    /// The trial's ring, read each turn.
    moved: PinnedScratch<'p, f64>,
    gradient: PinnedScratch<'p, f64>,
    epsilon: PinnedScratch<'p, f64>,
    info: PinnedScratch<'p, i32>,
    epsilon_ref: PinnedScratch<'p, f64>,
    vectors: PinnedScratch<'p, f64>,
    /// The reference's energy, once a GDM turn has been accepted.
    reference: Option<f64>,
    /// The ring's oldest pair and the pairs held.
    oldest: usize,
    held: usize,
    /// Rejected trials since the last accepted one.
    backtracks: usize,
    /// The accepted turns.
    pub accepted: usize,
    /// The rejected turns.
    pub rejected: usize,
    /// The largest rise of an accepted turn over its reference's energy.
    pub largest_rise: f64,
}

/// What the host decided of a GDM turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The trial is the new reference.
    Accepted,
    /// The trial's energy rose: the step is shortened.
    Rejected,
}

/// `Numerical` naming the first of GDM's three syevd flags `info` that
/// failed, in `who`'s turn.
fn flagged(info: &[i32], who: &str) -> Status {
    match info.iter().position(|&i| i != 0) {
        Some(at) => {
            let which = [
                "the rotation's κᵀκ",
                "F's occupied block",
                "F's virtual block",
            ][at];
            Err(Error::numerical(format!(
                "scf: {who}'s syevd of {which}: info = {}",
                info[at]
            )))
        }
        None => Ok(()),
    }
}

impl<'p> Minimiser<'p> {
    /// The host side at `n` AOs and `o` occupied orbitals, its spans
    /// carved from `scratch`, the constants uploaded into `g` (once a run,
    /// the copy's host end a tenant nothing writes again) and its flags
    /// zeroed on `gpu`'s stream.
    ///
    /// # Errors
    /// The enqueues' failure.
    pub fn new(
        gpu: &GpuResources,
        g: &mut GdmTenants<'_>,
        scratch: &'p Lease<'_>,
        host: GdmHost,
        (n, o): (usize, usize),
    ) -> Result<Self> {
        let pin = |span| scratch.pinned(GPU0, span);
        let mut h_constants = pin(host.constants);
        constants(n, &mut h_constants);
        drop(gpu.stream().upload(&mut g.constants, h_constants)?);
        // The rotation's flag before the first rotation: none failed.
        gpu.stream().zero(&mut g.info)?;
        let mut ring = pin(host.ring);
        ring.fill(0.0);
        Ok(Minimiser {
            n,
            o,
            current: 0,
            ring,
            moved: pin(host.moved),
            gradient: pin(host.gradient),
            epsilon: pin(host.epsilon),
            info: scratch.pinned(GPU0, host.info),
            epsilon_ref: pin(host.epsilon_ref),
            vectors: pin(host.vectors),
            reference: None,
            oldest: 0,
            held: 0,
            backtracks: 0,
            accepted: 0,
            rejected: 0,
            largest_rise: 0.0,
        })
    }

    /// The reference's energy, once a GDM turn has been accepted.
    pub fn reference(&self) -> Option<f64> {
        self.reference
    }

    /// A fresh minimisation in the same tenants, after `[scf]
    /// follow_instability` moved the orbitals: no reference and no
    /// history, so the next turn starts from the orbitals as they are; the
    /// counts and the largest rise kept, the run's.
    pub fn restart(&mut self) {
        (self.reference, self.oldest, self.held, self.backtracks) = (None, 0, 0, 0);
    }

    /// The pair slot the next accepted turn fills: the next free one, or
    /// the oldest once the ring is full.
    fn next_slot(&self) -> usize {
        if self.held < HISTORY {
            (self.oldest + self.held) % HISTORY
        } else {
            self.oldest
        }
    }

    /// The turn's start on `gpu`'s stream: about an accepted reference,
    /// the trial's orbitals `C_ref exp(K)` into `c` from the step in the
    /// reference's ring's first slot (`rotate`), with `w`, two
    /// `n × n_occ` products, and syevd's `work`; before the first, `c` is
    /// the orbitals the DIIS phase left.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn start<'a>(
        &self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'a>,
        c: &mut impl DeviceSliceMut<f64>,
        work: &mut DeviceScratch<'a, f64>,
        w: [&mut DeviceScratch<'a, f64>; 2],
    ) -> Status {
        if self.reference.is_none() {
            return Ok(());
        }
        let (n, o) = (self.n, self.o);
        let vo = (n - o) * o;
        let GdmTenants {
            c_ref,
            rings,
            gram,
            lambda,
            constants,
            values: [v0, v1],
            functions: [f0, f1, f2],
            scaled,
            product,
            info,
            ..
        } = g;
        let [w1, w2] = w;
        rotate(
            gpu,
            (n, o),
            &*c_ref,
            &part(&rings[self.current], 0, vo),
            Rotation {
                gram,
                lambda,
                constants: &*constants,
                values: [v0, v1],
                functions: [f0, f1, f2],
                scaled,
                kb: product,
                w: [w1, w2],
                work,
                info: &mut part_mut(info, 0, 1),
            },
            c,
        )
    }

    /// The turn after its J/K call and its Fock matrix `f` at the trial's
    /// orbitals `c`, on `gpu`'s stream: the pseudo-canonical orbitals and
    /// gradient (`pseudo_canonical`, through `fc`, `n × n`, and syevd's
    /// `work`); about an accepted reference, the history carried into
    /// their frame (`transport`) as the trial's ring, given the pair the
    /// trial would add in the slot it would take: the step, carried, and
    /// `4 F_ai` less the reference's gradient, carried.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn after_pass<'a>(
        &self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'a>,
        (f, c): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        fc: &mut DeviceScratch<'a, f64>,
        work: &mut DeviceScratch<'a, f64>,
    ) -> Status {
        let (n, o) = (self.n, self.o);
        let vo = (n - o) * o;
        g.canonical(gpu, (n, o), (f, c), fc, work)?;
        if self.reference.is_none() {
            return Ok(());
        }
        let [r0, r1] = &mut g.rings;
        let (from, into) = if self.current == 0 {
            (r0, r1)
        } else {
            (r1, r0)
        };
        transport(
            gpu,
            (n - o, o, SLOTS),
            (&g.u_v, &g.u_o),
            (&*from, &mut *into),
            &mut g.ring_product,
        )?;
        let slot = self.next_slot();
        let voi = blas_extent("vo", vo)?;
        let on = gpu.stream();
        on.copy_device(&mut g.product, &part(&*into, 0, vo))?;
        on.copy_device(&mut part_mut(into, (2 + slot) * vo, vo), &g.product)?;
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            4.0,
            &g.gradient,
            voi,
            -1.0,
            &part(&*into, vo, vo),
            voi,
            &mut g.product,
            voi,
        )?;
        gpu.stream().copy_device(
            &mut part_mut(into, (2 + HISTORY + slot) * vo, vo),
            &g.product,
        )
    }

    /// The turn's one read, after its last enqueue: the loop's `scalars`
    /// into `h_scalars`, E and `‖e‖²`, and GDM's flags, gradient, orbital
    /// energies and the trial's ring into their pinned ends, every copy
    /// joined, one wait. The host side and `h_scalars`, handed back.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    pub fn read<'q>(
        mut self,
        gpu: &GpuResources,
        g: &GdmTenants<'_>,
        (h_scalars, scalars): (PinnedScratch<'q, f64>, &impl DeviceSlice<f64>),
    ) -> Result<(Self, PinnedScratch<'q, f64>)> {
        let on = gpu.stream();
        let read = on
            .download(h_scalars, scalars)?
            .join(on.download(self.info, &g.info)?)?
            .join(on.download(self.gradient, &g.gradient)?)?
            .join(on.download(self.epsilon, &g.epsilon)?)?
            .join(on.download(self.moved, &g.rings[1 - self.current])?)?;
        let ((((h_scalars, info), gradient), epsilon), moved) = turn_read!(read)?;
        let failed = flagged(&info, "GDM");
        (self.info, self.gradient, self.epsilon, self.moved) = (info, gradient, epsilon, moved);
        failed?;
        Ok((self, h_scalars))
    }

    /// The turn's one read of a loop that takes its own steps in GDM's
    /// frame, TRAH's, after its last enqueue: the loop's `scalars` into
    /// `h_scalars`, E and `‖e‖²`, and GDM's flags, joined, one wait. The
    /// host side and `h_scalars`, handed back.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    pub fn read_flags<'q>(
        mut self,
        gpu: &GpuResources,
        g: &GdmTenants<'_>,
        (h_scalars, scalars): (PinnedScratch<'q, f64>, &impl DeviceSlice<f64>),
    ) -> Result<(Self, PinnedScratch<'q, f64>)> {
        let on = gpu.stream();
        let read = on
            .download(h_scalars, scalars)?
            .join(on.download(self.info, &g.info)?)?;
        let (h_scalars, info) = turn_read!(read)?;
        let failed = flagged(&info, "TRAH");
        self.info = info;
        failed?;
        Ok((self, h_scalars))
    }

    /// The line search's decision on the turn just read, its `energy`
    /// (electronic or total, as the reference's): a trial no more than
    /// [`rise_bar`] above its reference's energy, or the first, is
    /// accepted: its pseudo-canonical orbitals copied into the reference,
    /// its ring the reference's, its gradient and preconditioner kept, and
    /// the next step the L-BFGS one, capped; any other is rejected and its
    /// step [`shortened`]. The host decides and finds the step's
    /// coefficients on its copies; gpu0 forms the step from its own, on
    /// `gpu`'s stream.
    ///
    /// # Errors
    /// An enqueue's failure; `Numerical` when [`MAX_BACKTRACKS`] trials
    /// from a step with no history all rise.
    pub fn decide(
        &mut self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'_>,
        energy: f64,
    ) -> Result<Decision> {
        let (n, o) = (self.n, self.o);
        let v = n - o;
        let vo = v * o;
        if let Some(reference) = self.reference {
            let rise = energy - reference;
            if rise > rise_bar(n, reference) {
                self.rejected += 1;
                self.backtracks += 1;
                if self.backtracks >= MAX_BACKTRACKS {
                    if self.held == 0 {
                        return Err(Error::numerical(format!(
                            "scf: GDM's line search found no energy under {reference:.12} in \
                             {MAX_BACKTRACKS} trials along the preconditioned gradient"
                        )));
                    }
                    log::info!(
                        "scf: GDM: {MAX_BACKTRACKS} trials rose; the history dropped, the \
                         preconditioned gradient's step"
                    );
                    (self.held, self.oldest, self.backtracks) = (0, 0, 0);
                    self.step(gpu, g)?;
                } else {
                    let (kappa, rest) = self.ring.split_at_mut(vo);
                    let slope = dot(kappa, &rest[..vo]);
                    let t = shortened(rise, slope);
                    log::debug!(
                        "scf: GDM: the trial rose {rise:.3e} against a slope {slope:.3e}; the \
                         step shortened by {t:.3}"
                    );
                    kappa.iter_mut().for_each(|k| *k *= t);
                    let voi = blas_extent("vo", vo)?;
                    let ring = &mut g.rings[self.current];
                    gpu.geam(
                        OP_N,
                        OP_N,
                        voi,
                        1,
                        t,
                        &part(&*ring, 0, vo),
                        voi,
                        0.0,
                        &part(&*ring, 0, vo),
                        voi,
                        &mut g.product,
                        voi,
                    )?;
                    gpu.stream()
                        .copy_device(&mut part_mut(ring, 0, vo), &g.product)?;
                }
                return Ok(Decision::Rejected);
            }
            self.largest_rise = self.largest_rise.max(rise);
            // The trial's ring, with the new pair in the slot it took, is
            // the reference's.
            std::mem::swap(&mut self.ring, &mut self.moved);
            self.current = 1 - self.current;
            let slot = self.next_slot();
            let s = &self.ring[(2 + slot) * vo..(3 + slot) * vo];
            let y = &self.ring[(2 + HISTORY + slot) * vo..(3 + HISTORY + slot) * vo];
            // Curvature: a pair with sᵀy ≤ 0 would make the inverse
            // Hessian indefinite; the history starts again from it.
            if dot(s, y) <= 0.0 {
                log::debug!("scf: GDM: a pair of non-positive curvature; the history dropped");
                (self.held, self.oldest) = (0, 0);
            } else if self.held < HISTORY {
                self.held += 1;
            } else {
                self.oldest = (self.oldest + 1) % HISTORY;
            }
        }
        // The reference's gradient, 4 F_ai, and preconditioner, both sides.
        for (g_ref, &g_new) in self.ring[vo..2 * vo].iter_mut().zip(self.gradient.iter()) {
            *g_ref = 4.0 * g_new;
        }
        self.epsilon_ref.copy_from_slice(&self.epsilon);
        let voi = blas_extent("vo", vo)?;
        let ring = &mut g.rings[self.current];
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            4.0,
            &g.gradient,
            voi,
            0.0,
            &g.gradient,
            voi,
            &mut part_mut(ring, vo, vo),
            voi,
        )?;
        preconditioner(
            gpu,
            (v, o),
            (&g.epsilon, &g.constants),
            &mut g.precondition,
            &mut g.product,
        )?;
        gpu.stream().copy_device(&mut g.c_ref, &g.c_pc)?;
        self.step(gpu, g)?;
        (self.reference, self.backtracks) = (Some(energy), 0);
        self.accepted += 1;
        Ok(Decision::Accepted)
    }

    /// The next step into the reference's ring's first slot, both sides:
    /// the L-BFGS step `−H g` of the held pairs, capped at
    /// [`MAX_ROTATION`]. The host runs the two-loop recursion over its copy
    /// ([`direction`]), which gives the step as a combination of the
    /// preconditioned gradient and differences and the steps, and caps it
    /// ([`cap`]); gpu0 forms the same combination of its own vectors, each
    /// coefficient a host scalar of a `geam`, through the gradient and
    /// product tenants.
    ///
    /// # Errors
    /// An enqueue's failure.
    fn step(&mut self, gpu: &GpuResources, g: &mut GdmTenants<'_>) -> Status {
        let (v, o) = (self.n - self.o, self.o);
        let vo = v * o;
        let voi = blas_extent("vo", vo)?;
        let pairs = (self.oldest, self.held);
        let (alpha, beta) = direction(&mut self.ring, (v, o), pairs, &self.epsilon_ref);
        let t = cap(&mut self.ring, (v, o), &mut self.vectors);
        let slot = |j: usize| (self.oldest + j) % HISTORY;
        let GdmTenants {
            rings,
            gradient,
            product,
            precondition,
            ..
        } = g;
        let ring = &mut rings[self.current];
        // q = g − Σ α_j y_j, newest first, between the two tenants.
        let (mut a, mut b) = (gradient, product);
        gpu.stream().copy_device(&mut *a, &part(&*ring, vo, vo))?;
        for j in (0..self.held).rev() {
            let y = part(&*ring, (2 + HISTORY + slot(j)) * vo, vo);
            gpu.geam(
                OP_N, OP_N, voi, 1, 1.0, &*a, voi, -alpha[j], &y, voi, &mut *b, voi,
            )?;
            std::mem::swap(&mut a, &mut b);
        }
        // r = P q, then r + Σ (α_j − β_j) s_j, oldest first.
        gpu.dgmm(LEFT, voi, 1, &*a, voi, &*precondition, &mut *b, voi)?;
        std::mem::swap(&mut a, &mut b);
        for j in 0..self.held {
            let s = part(&*ring, (2 + slot(j)) * vo, vo);
            let c = alpha[j] - beta[j];
            gpu.geam(OP_N, OP_N, voi, 1, 1.0, &*a, voi, c, &s, voi, &mut *b, voi)?;
            std::mem::swap(&mut a, &mut b);
        }
        // κ = −t r.
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            -t,
            &*a,
            voi,
            0.0,
            &*a,
            voi,
            &mut part_mut(ring, 0, vo),
            voi,
        )
    }
}

/// `a·b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The L-BFGS step `−H g` into the ring's first slot, `v × o`, from the
/// reference's gradient in its second and the `held` pairs from `oldest`
/// (Nocedal's two-loop recursion), the initial inverse Hessian the
/// diagonal `1 / 4(ε_a − ε_i)` of the reference's orbital energies
/// `epsilon`, 0 at a pair at or under [`DENOMINATOR_FLOOR`], as
/// [`preconditioner`]'s. The recursion's coefficients, `α_j` and `β_j` by
/// pair from the oldest: the step is
/// `−(P (g − Σ α_j y_j) + Σ (α_j − β_j) s_j)`.
fn direction(
    ring: &mut [f64],
    (v, o): (usize, usize),
    (oldest, held): (usize, usize),
    epsilon: &[f64],
) -> ([f64; HISTORY], [f64; HISTORY]) {
    let vo = v * o;
    let (head, pairs) = ring.split_at_mut(2 * vo);
    let (q, gradient) = head.split_at_mut(vo);
    let (steps, differences) = pairs.split_at(HISTORY * vo);
    let pair = |j: usize| {
        let slot = (oldest + j) % HISTORY;
        (
            &steps[slot * vo..(slot + 1) * vo],
            &differences[slot * vo..(slot + 1) * vo],
        )
    };
    q.copy_from_slice(gradient);
    let (mut alpha, mut beta) = ([0.0; HISTORY], [0.0; HISTORY]);
    for j in (0..held).rev() {
        let (s, y) = pair(j);
        alpha[j] = dot(s, q) / dot(y, s);
        q.iter_mut().zip(y).for_each(|(q, y)| *q -= alpha[j] * y);
    }
    for i in 0..o {
        for a in 0..v {
            let gap = epsilon[o + a] - epsilon[i];
            q[a + v * i] = if gap > DENOMINATOR_FLOOR {
                q[a + v * i] / (4.0 * gap)
            } else {
                0.0
            };
        }
    }
    for j in 0..held {
        let (s, y) = pair(j);
        beta[j] = dot(y, q) / dot(y, s);
        let c = alpha[j] - beta[j];
        q.iter_mut().zip(s).for_each(|(q, s)| *q += c * s);
    }
    q.iter_mut().for_each(|q| *q = -*q);
    (alpha, beta)
}

/// The ring's first slot, a `v × o` step, scaled to a largest singular
/// value of at most [`MAX_ROTATION`], the value found by a power iteration
/// on κᵀκ through `vectors`, at least `v + o` long. The scale, at most 1.
fn cap(ring: &mut [f64], (v, o): (usize, usize), vectors: &mut [f64]) -> f64 {
    let kappa = &mut ring[..v * o];
    let (x, rest) = vectors.split_at_mut(o);
    let y = &mut rest[..v];
    x.fill(1.0 / (o as f64).sqrt());
    let mut sigma2 = 0.0;
    for _ in 0..100 {
        for (a, y) in y.iter_mut().enumerate() {
            *y = (0..o).map(|i| kappa[a + v * i] * x[i]).sum();
        }
        for (i, x) in x.iter_mut().enumerate() {
            *x = dot(&kappa[v * i..v * (i + 1)], y);
        }
        let norm = dot(x, x).sqrt();
        if norm == 0.0 {
            return 1.0;
        }
        x.iter_mut().for_each(|x| *x /= norm);
        let converged = (norm - sigma2).abs() <= 1e-10 * norm;
        sigma2 = norm;
        if converged {
            break;
        }
    }
    let sigma = sigma2.sqrt();
    if sigma > MAX_ROTATION {
        let t = MAX_ROTATION / sigma;
        kappa.iter_mut().for_each(|k| *k *= t);
        t
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::disallowed_methods,
        clippy::disallowed_macros,
        reason = "a test's own host arrays, read back on the host: the harness waits, not a task"
    )]

    use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
    use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};

    use super::{
        Canonical, HISTORY, ORDER, Rotation, SLOTS, cap, constants, direction, pseudo_canonical,
        rotate, shortened,
    };

    /// `data` uploaded into a device buffer.
    fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
        let mut d = budget.device::<T>(0, data.len());
        let mut p = budget.pinned::<T>(0, data.len());
        p.copy_from_slice(data);
        drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
        d
    }

    /// `d` downloaded, after the stream drains.
    fn read<T: Plain>(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<T>) -> Vec<T> {
        let host = budget.pinned::<T>(0, d.len());
        stream.download(host, d).unwrap().sync().unwrap().to_vec()
    }

    /// A fixed pseudo-random entry in ±½.
    fn entry(seed: usize, at: usize) -> f64 {
        ((seed * 104_729 + at * 7919) % 1013) as f64 / 1013.0 - 0.5
    }

    /// `n × n` symmetric, column-major, of fixed pseudo-random entries.
    fn symmetric(n: usize, seed: usize) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..=j {
                let x = entry(seed, i + n * j);
                (a[i + n * j], a[j + n * i]) = (x, x);
            }
        }
        a
    }

    /// The model's energy at orbitals `c` (`n × n`, `o` occupied):
    /// `D = 2 C_o C_oᵀ`, `F = H + D ∘ M`, `E = ½ tr D (H + F)`; F, E, and
    /// the sum of the terms' magnitudes, `½ Σ |D_ij (H + F)_ij|`.
    fn model(n: usize, o: usize, c: &[f64], h: &[f64], m: &[f64]) -> (Vec<f64>, f64, f64) {
        let d: Vec<f64> = (0..n * n)
            .map(|at| {
                let (i, j) = (at % n, at / n);
                2.0 * (0..o).map(|k| c[i + n * k] * c[j + n * k]).sum::<f64>()
            })
            .collect();
        let f: Vec<f64> = (0..n * n).map(|at| h[at] + d[at] * m[at]).collect();
        let terms = (0..n * n).map(|at| 0.5 * d[at] * (h[at] + f[at]));
        let (e, size) = terms.fold((0.0, 0.0), |(e, s), t| (e + t, s + t.abs()));
        (f, e, size)
    }

    /// The analytic gradient against a central finite difference of the
    /// energy along a fixed κ (`docs/testing.md`, "Acceptance criteria"),
    /// over a model of the closed shell's energy with the DF-RHF one's
    /// structure: `n = 12` orthonormal orbitals (syevd's eigenvectors of a
    /// fixed symmetric matrix), 4 occupied, a fixed symmetric H, and for
    /// `J − K/2` the linear map `D ↦ D ∘ M`, M symmetric, self-adjoint
    /// under `tr(A B)` as the DF J and K are, so `E = ½ tr D (H + F)` is
    /// quadratic in D with gradient F and `dE/dκ = 4 F_ai`. The trial
    /// orbitals at `±h κ` and `±2h κ` are `rotate`'s, the gradient
    /// `pseudo_canonical`'s `U_vᵀ F_ai U_o`, so the derivative along κ is
    /// `4 Σ (U_vᵀ κ U_o) ∘ that`. The bar is twice the difference's error
    /// estimate: its truncation `|D(2h) − D(h)| / 3` (Richardson's, the
    /// error being `O(h²)`) plus its rounding `ε_E / h`, `ε_E = n ε Σ|terms|`
    /// the energy's (`√N ε` over its `N = n²` terms). The difference is
    /// taken each run by decision, four model energies in milliseconds
    /// (`docs/testing.md`, "Finite-difference references are generated,
    /// not recomputed").
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "one model's energy as a closure over its matrices, then its difference and its gradient"
    )]
    fn the_gradient_is_the_energys_derivative_along_a_rotation() {
        let (n, o) = (12, 4);
        let v = n - o;
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
        let budget = ledger.budget("test");
        let gpu = GpuResources::new(0, 0);
        let held = gpu.lock().unwrap();
        let lwork = held.syevd_lwork(n).unwrap();
        let h = symmetric(n, 1);
        let m: Vec<f64> = symmetric(n, 2).iter().map(|x| 0.2 * x.abs()).collect();
        let kappa: Vec<f64> = (0..v * o).map(|at| 0.2 * entry(3, at)).collect();
        let zeros = |len: usize| vec![0.0; len];
        let mut constants_host = zeros(n + 3 * (ORDER + 1));
        constants(n, &mut constants_host);

        // C_ref: the eigenvectors of a fixed symmetric matrix.
        let stream = held.stream();
        let mut c_ref = device(&budget, stream, &symmetric(n, 4));
        let mut work = device(&budget, stream, &zeros(lwork));
        let mut info = device(&budget, stream, &[0i32; 3]);
        let mut w_ref = device(&budget, stream, &zeros(n));
        held.syevd(n, &mut c_ref, &mut w_ref, &mut work, &mut info)
            .unwrap();
        let stream = held.stream();
        let c_host = read(&budget, stream, &c_ref);

        // The energy at C_ref exp(t K), and its magnitude.
        let mut at = |t: f64| {
            let stream = held.stream();
            let scaled: Vec<f64> = kappa.iter().map(|k| t * k).collect();
            let kappa_d = device(&budget, stream, &scaled);
            let consts = device(&budget, stream, &constants_host);
            let mut c = device(&budget, stream, &zeros(n * n));
            let mut bufs: Vec<DeviceBuf<f64>> = [o * o, o, 3 * o, 3 * o, o * o, o * o, o * o]
                .into_iter()
                .chain([o * o, v * o, n * o, n * o])
                .map(|len| device(&budget, stream, &zeros(len)))
                .collect();
            let [gram, lambda, v0, v1, f0, f1, f2, scaled_b, kb, w1, w2] = &mut bufs[..] else {
                unreachable!()
            };
            rotate(
                &held,
                (n, o),
                &c_ref,
                &kappa_d,
                Rotation {
                    gram,
                    lambda,
                    constants: &consts,
                    values: [v0, v1],
                    functions: [f0, f1, f2],
                    scaled: scaled_b,
                    kb,
                    w: [w1, w2],
                    work: &mut work,
                    info: &mut info,
                },
                &mut c,
            )
            .unwrap();
            let c = read(&budget, held.stream(), &c);
            let (_, e, size) = model(n, o, &c, &h, &m);
            (e, size)
        };
        let step = 1e-3;
        let difference =
            |t: f64, at: &mut dyn FnMut(f64) -> (f64, f64)| (at(t).0 - at(-t).0) / (2.0 * t);
        let (d1, d2) = (difference(step, &mut at), difference(2.0 * step, &mut at));
        let (_, size) = at(0.0);

        // The analytic derivative at κ = 0.
        let (f, _, _) = model(n, o, &c_host, &h, &m);
        let stream = held.stream();
        let f_d = device(&budget, stream, &f);
        let mut fc = device(&budget, stream, &zeros(n * n));
        let mut u_o = device(&budget, stream, &zeros(o * o));
        let mut u_v = device(&budget, stream, &zeros(v * v));
        let mut epsilon = device(&budget, stream, &zeros(n));
        let mut gradient = device(&budget, stream, &zeros(v * o));
        let mut product = device(&budget, stream, &zeros(v * o));
        let mut c_pc = device(&budget, stream, &zeros(n * n));
        pseudo_canonical(
            &held,
            (n, o),
            &f_d,
            &c_ref,
            Canonical {
                fc: &mut fc,
                u_o: &mut u_o,
                u_v: &mut u_v,
                epsilon: &mut epsilon,
                gradient: &mut gradient,
                product: &mut product,
                c_pc: &mut c_pc,
                work: &mut work,
                info: &mut info,
            },
        )
        .unwrap();
        let stream = held.stream();
        let (u_o, u_v, g) = (
            read(&budget, stream, &u_o),
            read(&budget, stream, &u_v),
            read(&budget, stream, &gradient),
        );
        assert_eq!(read(&budget, stream, &info), [0, 0, 0], "the eigensolves");
        // κ in the pseudo-canonical frame, U_vᵀ κ U_o.
        let mut analytic = 0.0;
        for i in 0..o {
            for a in 0..v {
                let k: f64 = (0..v)
                    .map(|b| {
                        let row: f64 = (0..o).map(|j| kappa[b + v * j] * u_o[j + o * i]).sum();
                        u_v[b + v * a] * row
                    })
                    .sum();
                analytic += 4.0 * k * g[a + v * i];
            }
        }
        let truncation = (d2 - d1).abs() / 3.0;
        let rounding = n as f64 * f64::EPSILON * size / step;
        let bar = 2.0 * (truncation + rounding);
        println!(
            "dE/dt: analytic {analytic:.15e}, central {d1:.15e} (2h {d2:.15e}); |diff| {:.1e} \
             against {bar:.1e} (truncation {truncation:.1e}, rounding {rounding:.1e})",
            (d1 - analytic).abs()
        );
        assert!(
            analytic.abs() > 1e-2,
            "a direction with a slope: {analytic}"
        );
        assert!((d1 - analytic).abs() <= bar, "{d1} against {analytic}");
    }

    /// The backtracking factor is the quadratic's minimum, clamped to
    /// [0.1, 0.5]: a rise of `−slope` puts the minimum at t = ¼, a large
    /// rise at the floor, none at the ceiling, and a step that was no
    /// descent at the floor.
    #[test]
    fn a_rejected_step_is_shortened_by_the_quadratics_minimum() {
        assert_eq!(shortened(1.0, -1.0), 0.25);
        assert_eq!(shortened(1e3, -1.0), 0.1);
        assert_eq!(shortened(0.0, -1.0), 0.5);
        assert_eq!(shortened(2.0, 1.0), 0.1);
        // A trial that rose by its slope exactly: no quadratic, the ceiling.
        assert_eq!(shortened(-1.0, -1.0), 0.5);
    }

    /// With no history the L-BFGS step is the preconditioned gradient's
    /// descent, `−g / 4(ε_a − ε_i)`, and a pair whose gap is at or under
    /// `DENOMINATOR_FLOOR` is not moved: one occupied orbital, two
    /// virtual, the second degenerate with it to 1e-9.
    #[test]
    fn the_first_step_descends_the_preconditioned_gradient() {
        let (v, o) = (2, 1);
        let mut ring = [0.0; SLOTS * 2];
        ring[2..4].copy_from_slice(&[3.0, 5.0]);
        let (alpha, beta) = direction(&mut ring, (v, o), (0, 0), &[-1.0, 0.5, -1.0 + 1e-9]);
        assert_eq!(ring[..2], [-0.5, -0.0]);
        assert_eq!((alpha, beta), ([0.0; HISTORY], [0.0; HISTORY]));
    }

    /// A step of no rotation is left as it is, its scale 1; one past the
    /// largest rotation is scaled to it.
    #[test]
    fn a_zero_step_is_not_scaled() {
        let (v, o) = (3, 2);
        let mut vectors = [0.0; 5];
        let mut ring = [0.0; 6];
        assert_eq!(cap(&mut ring, (v, o), &mut vectors), 1.0);
        assert_eq!(ring, [0.0; 6]);
        // κ = diag(2, 1) in its 3 × 2: σ_max = 2, scaled by a quarter.
        let mut ring = [2.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let t = cap(&mut ring, (v, o), &mut vectors);
        assert!((t - 0.25).abs() < 1e-9, "{t}");
        assert!((ring[0] - 0.5).abs() < 1e-9, "{ring:?}");
    }
}
