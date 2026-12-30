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
//! ([`preconditioner`]), a pair at or under
//! [`DENOMINATOR_FLOOR`](crate::DENOMINATOR_FLOOR), the CPHF's pair
//! floor, given 0: the recipes' inverse square root's floor,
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

mod minimiser;
mod rotation;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, blas_extent, part, part_mut};
pub use minimiser::{Decision, Minimiser};
pub use rotation::preconditioner;
use rotation::{Canonical, Rotation, pseudo_canonical, rotate};
use serde::Deserialize;

use crate::{GPU0, OP_N};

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
            n,
            o,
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
            n,
            o,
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

/// `a·b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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

    use super::minimiser::{cap, direction};
    use super::rotation::constants;
    use super::{Canonical, HISTORY, ORDER, Rotation, SLOTS, pseudo_canonical, rotate, shortened};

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
                n,
                o,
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
            n,
            o,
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
        let (alpha, beta) = direction(&mut ring, v, o, 0, 0, &[-1.0, 0.5, -1.0 + 1e-9]);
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
        assert_eq!(cap(&mut ring, v, o, &mut vectors), 1.0);
        assert_eq!(ring, [0.0; 6]);
        // κ = diag(2, 1) in its 3 × 2: σ_max = 2, scaled by a quarter.
        let mut ring = [2.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let t = cap(&mut ring, v, o, &mut vectors);
        assert!((t - 0.25).abs() < 1e-9, "{t}");
        assert!((ring[0] - 0.5).abs() < 1e-9, "{ring:?}");
    }
}
