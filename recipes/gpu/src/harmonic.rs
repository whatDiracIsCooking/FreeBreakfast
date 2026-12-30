//! The harmonic analysis of a Cartesian Hessian on gpu0: its frequencies,
//! translations and rotations projected out (`docs/hessian.md`,
//! "Frequencies"; `docs/hessian/hessian.tex`, Part I).
//!
//! `fb-steps`'
//! `hessian`, `mp2_hessian` and `cubic` steps call it, each handing the
//! atoms' masses and positions as a pair of slices. A port of
//! `cpp-final:src/geometry/frequencies.cpp`, whose two eigensolves are one
//! here; its callers take the most abundant isotope's masses
//! ([`fb_core::constants::ISOTOPE_MASSES`]) where the C++ tree took the
//! averaged ones.
//!
//! With `M` the atoms' masses in daltons, each three times, and the
//! Hessian H in hartree/bohr²:
//!
//! 1. **On the host**, into the caller's pinned scratch: the mass-weighted
//!    `H_m = M^(−1/2) H M^(−1/2)`, and Q, the rigid motions' orthonormal
//!    basis in the same coordinates: the three translations `√m_a e_k`,
//!    then the three rotations `√m_a (e_k × r_a)` about the centre of mass,
//!    by modified Gram-Schmidt. A rotation whose remainder after the
//!    earlier vectors has a squared norm at or below `LINEAR`, 1e-8, of the
//!    second moment `Σ m_a |r_a|²` is dropped, so a linear molecule keeps
//!    five, and one atom three.
//! 2. **On gpu0**, `P H_m P` with `P = 1 − Q Qᵀ`, as
//!    `H_m − Q Uᵀ − U Qᵀ` at `T = H_m Q`, `S = Qᵀ T`, `U = T − ½ Q S`, then
//!    the one `3 n_atom` eigensolve, `syevd`, each eigenvector's sign by
//!    [`orient_columns`], the SCF's orbitals' convention, not the solver's
//!    run-dependent one, and `W = Qᵀ V` of the eigenvectors.
//! 3. **On the host**, after one read of the eigenvalues, W and the
//!    solver's flag: the k eigenvectors with the largest `|Wᵀ e_j|²`, those
//!    inside Q's span, are the projected modes, whose eigenvalues are zero
//!    but for rounding; each other eigenvalue λ is the wavenumber
//!    `sign(λ) √(|λ| / (m_u / m_e)) · E_h / (h c)`
//!    ([`ELECTRON_MASSES_PER_DALTON`], [`WAVENUMBERS_PER_HARTREE`]), an
//!    imaginary frequency negative.
//! 4. **The IR intensities**, when the caller hands a dipole derivative
//!    `∂μ_c/∂x` (`docs/hessian.md`, "Intensities"): on gpu0 after the
//!    eigensolve, `∂μ/∂Q = Vᵀ M^(−1/2) ∂μ/∂x`, each mode's derivative along
//!    its normal coordinate in e/√Da, read with the eigenvalues; then on
//!    the host each internal mode's `I = K |∂μ/∂Q|²` in km/mol
//!    ([`KM_PER_MOL_PER_E2_DALTON`]), `pyscf.hessian.thermo`'s normal modes
//!    `L = M^(−1/2) V` against the derivative.
//!
//! PySCF's `pyscf.hessian.thermo.harmonic_analysis` diagonalizes the same
//! operator in a basis of the complement instead; the two agree to the
//! eigensolve's rounding, and its CODATA 2014 conversion moves a frequency
//! by about 1e-8 of itself from this one's CODATA 2018.
//!
//! **Its arrays are the caller's step scratch**, laid out by
//! [`Harmonic::new`] in `mem_budget` and again in the body: on gpu0, H_m (then
//! the eigenvectors), Q, T (then U), S, the eigenvalues, W, syevd's work,
//! its flag, the mass-weighted dipole derivative and `∂μ/∂Q`; pinned, H_m's,
//! Q's and the dipole derivative's host ends and the read's.

#![forbid(unsafe_code)]

use contracts::{debug_requires, requires};
use fb_core::constants::{
    ELECTRON_MASSES_PER_DALTON, KM_PER_MOL_PER_E2_DALTON, WAVENUMBERS_PER_HARTREE,
};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, part, part_mut};

use crate::orient_columns;

/// The GPU the analysis runs on: the privileged one.
const GPU0: usize = 0;

/// The rigid motions at most: three translations and three rotations.
const RIGID: usize = 6;

/// The share of the second moment `Σ m_a |r_a|²` at or below which a
/// rotation's remainder, after the translations and the earlier rotations,
/// is dropped as the rotation about a linear molecule's axis.
const LINEAR: f64 = 1e-8;

/// What the analysis found.
#[derive(Clone, Copy, Debug)]
pub struct Vibrations {
    /// The internal modes, `3 n_atom − 6`, `3 n_atom − 5` for a linear
    /// molecule: their wavenumbers lead the caller's slice, ascending.
    pub modes: usize,
    /// The largest `|λ|` of the projected modes over the largest `|λ|`
    /// of all: rounding, the projection's check.
    pub projected: f64,
}

/// An analysis's tenants of the caller's scratch, for `n_atom` atoms: the
/// one layout `mem_budget` declares and the body carves.
pub struct Harmonic {
    n: usize,
    hessian: Span<f64>,
    q: Span<f64>,
    t: Span<f64>,
    s: Span<f64>,
    values: Span<f64>,
    w: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    dmu: Span<f64>,
    dq: Span<f64>,
    h_hessian: Span<f64>,
    h_q: Span<f64>,
    h_values: Span<f64>,
    h_w: Span<f64>,
    h_info: Span<i32>,
    h_dmu: Span<f64>,
    h_dq: Span<f64>,
}

impl Harmonic {
    /// The analysis's tenants, after what `device` and `pinned` already
    /// hold, at `n = 3 n_atom` and syevd's work `lwork` at order n
    /// ([`GpuResources::syevd_lwork`]): `n² + 25 n + 36 + lwork` doubles and a flag of
    /// gpu0's device scratch, and `n² + 19 n` doubles and a flag of its
    /// pinned.
    #[requires(
        fits_i32!(n_atom.checked_mul(3).and_then(|n| n.checked_mul(n))),
        "the 3 n_atom order's square fits a 32-bit index"
    )]
    #[debug_requires(le!(1, n_atom), "an atom")]
    pub fn new(device: &mut Layout, pinned: &mut Layout, n_atom: usize, lwork: usize) -> Self {
        let n = 3 * n_atom;
        Self {
            n,
            hessian: device.span(n * n),
            q: device.span(RIGID * n),
            t: device.span(RIGID * n),
            s: device.span(RIGID * RIGID),
            values: device.span(n),
            w: device.span(RIGID * n),
            work: device.span(lwork),
            info: device.span(1),
            dmu: device.span(3 * n),
            dq: device.span(3 * n),
            h_hessian: pinned.span(n * n),
            h_q: pinned.span(RIGID * n),
            h_values: pinned.span(n),
            h_w: pinned.span(RIGID * n),
            h_info: pinned.span(1),
            h_dmu: pinned.span(3 * n),
            h_dq: pinned.span(3 * n),
        }
    }

    /// The harmonic analysis of `hessian`, `3 n_atom × 3 n_atom` in
    /// hartree/bohr², symmetric, row `3 a + k` the derivative by atom a's
    /// coordinate k, at the atoms' masses in daltons and positions in
    /// bohr, in the same order (`Molecule::masses` and `positions` of
    /// `fb-basis`): the internal
    /// modes' wavenumbers in cm⁻¹ into the head of `frequencies`,
    /// ascending, an imaginary one negative. With `infrared`, a dipole
    /// derivative `∂μ_c/∂x` in e (e bohr per bohr), `3 n_atom × 3` at
    /// `3 x + c`, and the slice the modes' IR intensities go to: each
    /// internal mode's intensity in km/mol into its head, in the
    /// frequencies' order. With `modes`, a span of the caller's pinned
    /// scratch of `(3 n_atom)²` doubles that the eigenvectors V come down
    /// into, and the slice the modes go to: the internal modes' Cartesian
    /// displacements `L = M^(−1/2) V` in 1/√Da into its head, `3 n_atom`
    /// doubles a mode, column after column in the frequencies' order (the
    /// cubic force constants' transform, `docs/cubic.md`, "What a run
    /// writes"), each mode's sign the one [`orient_columns`] gives its
    /// column of V, so a mode of a nondegenerate frequency takes one sign
    /// on every run. Everything on the device is on gpu0's stream; the call
    /// enqueues every read before it waits on the first.
    ///
    /// # Errors
    /// `Numerical` when the solver's flag is not 0; or an enqueue's or the
    /// read's failure.
    #[debug_requires(
        eq!(masses.len(), positions.len())
            && eq!(3 * masses.len(), self.n)
            && eq!(hessian.len(), self.n * self.n)
            && le!(self.n, frequencies.len()),
        "a mass per position, the atoms the layout's, the Hessian 3 n_atom square, and \
         frequencies holds a value per coordinate"
    )]
    #[debug_requires(
        infrared
            .as_ref()
            .is_none_or(|(dmu, i)| dmu.len() == 3 * self.n && i.len() >= self.n),
        "the dipole derivative is 3 n_atom × 3 and the intensities hold a value per coordinate"
    )]
    #[debug_requires(
        masses.iter().all(|&m| m > 0.0),
        "every atom has a mass, none a ghost"
    )]
    #[debug_requires(
        modes.as_ref().is_none_or(|(_, l)| l.len() >= self.n * self.n),
        "the modes hold 3 n_atom values a coordinate"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn analyse(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        (masses, positions): (&[f64], &[Double3]),
        hessian: &[f64],
        frequencies: &mut [f64],
        infrared: Option<(&[f64], &mut [f64])>,
        modes: Option<(Span<f64>, &mut [f64])>,
    ) -> Result<Vibrations> {
        let Self {
            n,
            hessian: d_hessian,
            q,
            t,
            s,
            values,
            w,
            work,
            info,
            h_hessian,
            h_q,
            h_values,
            h_w,
            h_info,
            dmu,
            dq,
            h_dmu,
            h_dq,
        } = self;
        let sqrt_mass = |i: usize| masses[i / 3].sqrt();

        // 1. H_m and Q on the host, in the pinned staging.
        let mut h = scratch.pinned(GPU0, h_hessian);
        for j in 0..n {
            for i in 0..n {
                h[i + n * j] = hessian[i * n + j] / (sqrt_mass(i) * sqrt_mass(j));
            }
        }
        let mut hq = scratch.pinned(GPU0, h_q);
        let k = rigid_basis(masses, positions, &mut hq);

        // 2. P H_m P, its eigensolve and W = Qᵀ V on gpu0.
        let mut d = Tenants {
            h: scratch.device(GPU0, d_hessian),
            q: scratch.device(GPU0, q),
            t: scratch.device(GPU0, t),
            s: scratch.device(GPU0, s),
            values: scratch.device(GPU0, values),
            w: scratch.device(GPU0, w),
            work: scratch.device(GPU0, work),
            info: scratch.device(GPU0, info),
            dq: scratch.device(GPU0, dq),
        };
        // Dropped: each staging is a tenant of the lease, carved until the
        // step-end sync, and nothing rewrites it, so its leak costs nothing.
        drop(gpu.stream().upload(&mut d.h, h)?);
        drop(gpu.stream().upload(&mut d.q, hq)?);
        d.eigensolve(gpu, n, k)?;
        let dipole = infrared.as_ref().map(|(dipole, _)| *dipole);
        d.dipole_derivative(gpu, scratch, masses, dipole, h_dmu, dmu)?;
        let infrared = infrared.map(|(_, intensities)| intensities);
        let (d_h, d_values, d_info, d_dq) = (&d.h, &d.values, &d.info, &d.dq);
        let w_kn = &part(&d.w, 0, k * n);

        // 3. One read after the last enqueue: the eigenvalues, W, the flag
        // and ∂μ/∂Q.
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, h_values), d_values)?
            .join(stream.download(scratch.pinned(GPU0, h_w), w_kn)?)?
            .join(stream.download(scratch.pinned(GPU0, h_info), d_info)?)?
            .join(stream.download(scratch.pinned(GPU0, h_dq), d_dq)?)?;
        let (vectors, modes) = match modes {
            Some((span, l)) => (
                Some(stream.download(scratch.pinned(GPU0, span), d_h)?),
                Some(l),
            ),
            None => (None, None),
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let (((lambda, w), flag), dq) = read.sync()?;
        if flag[0] != 0 {
            return Err(Error::numerical(format!(
                "the harmonic analysis's syevd at order {n}: info = {}",
                flag[0]
            )));
        }
        let (rigid, projected) = rigid_modes(n, k, &lambda, &w);
        // V, enqueued before the first wait, so this one finds it landed.
        let vectors = match vectors {
            #[expect(
                clippy::disallowed_methods,
                reason = "the eigenvectors, enqueued before the flag's read (docs/gpu_layer.md, \"The runtime\")"
            )]
            Some(pending) => Some(pending.sync()?),
            None => None,
        };
        let landed = Landed {
            lambda: &lambda,
            dq: &dq,
            vectors: vectors.as_deref(),
        };
        let out = Spectrum {
            frequencies,
            intensities: infrared,
            modes,
        };
        let modes = internal_modes(masses, &rigid[..k], &landed, out);
        Ok(Vibrations { modes, projected })
    }
}

/// The analysis's device tenants carved, through the eigensolve.
struct Tenants<'a> {
    /// The mass-weighted Hessian, then its eigenvectors V.
    h: DeviceScratch<'a, f64>,
    q: DeviceScratch<'a, f64>,
    t: DeviceScratch<'a, f64>,
    s: DeviceScratch<'a, f64>,
    values: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    /// `∂μ/∂Q`, `n × 3`.
    dq: DeviceScratch<'a, f64>,
}

impl Tenants<'_> {
    /// `P H_m P` over H_m for the `k` rigid motions in Q, its eigensolve
    /// with each eigenvector's sign fixed, and `W = Qᵀ V`, on gpu0.
    fn eigensolve(&mut self, gpu: &GpuResources, n: usize, k: usize) -> Status {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Harmonic::new's contract holds n to an i32, and k is at most RIGID"
        )]
        let (ni, ki) = (n as i32, k as i32);
        let d_h = &mut self.h;
        let (t_nk, s_kk) = (
            &mut part_mut(&mut self.t, 0, n * k),
            &mut part_mut(&mut self.s, 0, k * k),
        );
        let q_nk = &part(&self.q, 0, n * k);
        // T = H_m Q, S = Qᵀ T, U = T − ½ Q S over T.
        gpu.gemm(
            OP_N, OP_N, ni, ki, ni, 1.0, &*d_h, ni, q_nk, ni, 0.0, t_nk, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ki, ki, ni, 1.0, q_nk, ni, t_nk, ni, 0.0, s_kk, ki,
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, ki, ki, -0.5, q_nk, ni, s_kk, ki, 1.0, t_nk, ni,
        )?;
        // H_m − Q Uᵀ − U Qᵀ.
        gpu.gemm(
            OP_N, OP_T, ni, ni, ki, -1.0, q_nk, ni, t_nk, ni, 1.0, d_h, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, ki, -1.0, t_nk, ni, q_nk, ni, 1.0, d_h, ni,
        )?;
        gpu.syevd(n, d_h, &mut self.values, &mut self.work, &mut self.info)?;
        // Each eigenvector's sign by the recipes' convention, not syevd's,
        // which follows round-off from run to run, before anything
        // reads V.
        orient_columns(gpu, ni, ni, d_h, ni)?;
        // W = Qᵀ V, k × n.
        let w_kn = &mut part_mut(&mut self.w, 0, k * n);
        gpu.gemm(
            OP_T, OP_N, ki, ni, ni, 1.0, q_nk, ni, &*d_h, ni, 0.0, w_kn, ki,
        )
    }
}

impl Tenants<'_> {
    /// `∂μ/∂Q = Vᵀ M^(−1/2) ∂μ/∂x`, `n × 3`, from the dipole derivative
    /// staged column-major through `h_dmu` into `dmu`; zeros without one.
    ///
    /// The zeros are read and dropped: the read is one shape either way.
    fn dipole_derivative(
        &mut self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        masses: &[f64],
        dipole: Option<&[f64]>,
        h_dmu: Span<f64>,
        dmu: Span<f64>,
    ) -> Status {
        let Some(dipole) = dipole else {
            return gpu.stream().zero(&mut self.dq);
        };
        let n = 3 * masses.len();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Harmonic::new's contract holds n to an i32"
        )]
        let ni = n as i32;
        let mut h = scratch.pinned(GPU0, h_dmu);
        for x in 0..n {
            for c in 0..3 {
                h[x + n * c] = dipole[3 * x + c] / masses[x / 3].sqrt();
            }
        }
        let mut d_dmu = scratch.device(GPU0, dmu);
        // Dropped, as the Hessian's staging is.
        drop(gpu.stream().upload(&mut d_dmu, h)?);
        let (v, to) = (&self.h, &mut self.dq);
        gpu.gemm(OP_T, OP_N, ni, 3, ni, 1.0, v, ni, &d_dmu, ni, 0.0, to, ni)
    }
}

/// What the analysis's reads brought down, for the modes' loop.
struct Landed<'s> {
    /// The eigenvalues, ascending.
    lambda: &'s [f64],
    /// `∂μ/∂Q`, `n × 3` column-major.
    dq: &'s [f64],
    /// The eigenvectors V, where the modes were asked.
    vectors: Option<&'s [f64]>,
}

/// Where the internal modes' results go: the analysis's outputs.
struct Spectrum<'s> {
    frequencies: &'s mut [f64],
    intensities: Option<&'s mut [f64]>,
    modes: Option<&'s mut [f64]>,
}

/// The `k` modes most inside Q's span, by their weights in `w = Qᵀ V`
/// (`k × n`), and the largest `|λ|` among them over the largest of all.
///
/// By selection: k is at most 6.
fn rigid_modes(n: usize, k: usize, lambda: &[f64], w: &[f64]) -> ([usize; RIGID], f64) {
    let weight = |j: usize| w[k * j..k * (j + 1)].iter().map(|e| e * e).sum::<f64>();
    let mut rigid = [usize::MAX; RIGID];
    for r in 0..k {
        rigid[r] = (0..n)
            .filter(|j| !rigid[..r].contains(j))
            .max_by(|&a, &b| weight(a).total_cmp(&weight(b)))
            .unwrap_or(0);
    }
    let largest = lambda.iter().fold(0.0_f64, |l, e| l.max(e.abs()));
    let projected = rigid[..k]
        .iter()
        .fold(0.0_f64, |l, &j| l.max(lambda[j].abs()));
    let ratio = if largest > 0.0 {
        projected / largest
    } else {
        0.0
    };
    (rigid, ratio)
}

/// Each mode outside `rigid` into the outputs' heads, in the
/// eigenvalues' order: its wavenumber, its intensity and its Cartesian
/// displacements where asked; their count.
fn internal_modes(
    masses: &[f64],
    rigid: &[usize],
    landed: &Landed<'_>,
    mut out: Spectrum<'_>,
) -> usize {
    let n = landed.lambda.len();
    let sqrt_mass = |i: usize| masses[i / 3].sqrt();
    let mut internal = 0;
    for (j, &value) in landed.lambda.iter().enumerate() {
        if rigid.contains(&j) {
            continue;
        }
        if let (Some(v), Some(l)) = (landed.vectors, out.modes.as_deref_mut()) {
            for x in 0..n {
                l[x + n * internal] = v[x + n * j] / sqrt_mass(x);
            }
        }
        let modes = internal;
        let omega = (value.abs() / ELECTRON_MASSES_PER_DALTON).sqrt() * WAVENUMBERS_PER_HARTREE;
        out.frequencies[modes] = if value < 0.0 { -omega } else { omega };
        if let Some(intensities) = out.intensities.as_deref_mut() {
            let squared: f64 = (0..3).map(|c| landed.dq[j + n * c].powi(2)).sum();
            intensities[modes] = KM_PER_MOL_PER_E2_DALTON * squared;
        }
        internal += 1;
    }
    internal
}

/// The rigid motions' orthonormal basis in mass-weighted coordinates into
/// the head of `q`, column after column of `3 masses.len()`, at the atoms'
/// `masses` and `positions`: the three translations, then each rotation
/// about the centre of mass whose remainder is above [`LINEAR`] of the
/// second moment; their count.
fn rigid_basis(masses: &[f64], positions: &[Double3], q: &mut [f64]) -> usize {
    let n = 3 * masses.len();
    let atoms = || masses.iter().copied().zip(positions.iter().copied());
    let total: f64 = masses.iter().sum();
    let centre = atoms().fold([0.0; 3], |c, (m, p)| {
        [c[0] + m * p.x, c[1] + m * p.y, c[2] + m * p.z]
    });
    let centre = centre.map(|c| c / total);
    let r = |p: Double3| [p.x - centre[0], p.y - centre[1], p.z - centre[2]];
    let moment: f64 = atoms()
        .map(|(m, p)| m * r(p).iter().map(|e| e * e).sum::<f64>())
        .sum();

    let mut k = 0;
    for motion in 0..RIGID {
        // The candidate into column k: √m_a e_c, or √m_a (e_c × r_a).
        for (i, (m, p)) in atoms().enumerate() {
            let (s, p) = (m.sqrt(), r(p));
            let v = match motion {
                0..3 => {
                    let mut e = [0.0; 3];
                    e[motion] = 1.0;
                    e
                }
                3 => [0.0, -p[2], p[1]],
                4 => [p[2], 0.0, -p[0]],
                _ => [-p[1], p[0], 0.0],
            };
            for c in 0..3 {
                q[k * n + 3 * i + c] = s * v[c];
            }
        }
        // Less its part along the kept columns, twice for orthogonality.
        let (kept, column) = q.split_at_mut(k * n);
        let column = &mut column[..n];
        for _ in 0..2 {
            for u in kept.chunks_exact(n) {
                let dot: f64 = u.iter().zip(column.iter()).map(|(a, b)| a * b).sum();
                for (c, e) in column.iter_mut().zip(u) {
                    *c -= dot * e;
                }
            }
        }
        let norm2: f64 = column.iter().map(|e| e * e).sum();
        if motion >= 3 && norm2 <= LINEAR * moment {
            continue;
        }
        let scale = norm2.sqrt().recip();
        column.iter_mut().for_each(|e| *e *= scale);
        k += 1;
    }
    k
}

pub mod cubic;
#[cfg(test)]
mod tests;
