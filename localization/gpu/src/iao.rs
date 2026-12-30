//! The intrinsic atomic orbitals of `mode = "ibo"` (Knizia, J. Chem.
//! Theory Comput. 9, 4834 (2013), Appendix C), the port of
//! `cpp-final:src/localization/ibo`.
//!
//! They are a minimal basis, one function per
//! MINAO function, polarized by the molecule just enough to span its
//! occupied orbitals exactly. With `S1` the basis's overlap, `S2` MINAO's,
//! `S12` the one between them and `C` every occupied column (both blocks
//! of an open shell, so the IAOs span each),
//!
//! ```text
//! P12 = S1⁻¹ S12,   C~ = orth(S1⁻¹ S12 S2⁻¹ S12ᵀ C)
//! A   = P12 − C E − C~ F + 2 C O F,   E = Cᵀ S12, F = C~ᵀ S12, O = Cᵀ S1 C~
//! IAO = orth(A),   orth(X) = X (Xᵀ S1 X)^-1/2
//! ```
//!
//! `A` is the paper's `(C Cᵀ S1 C~ C~ᵀ S1 + (1 − C Cᵀ S1)(1 − C~ C~ᵀ S1)) P12`
//! with `S1 P12 = S12` folded in, so no `n × n` product is formed.
//!
//! **The inverses are applied, never formed.** `S1⁻¹ B` is `X (X B)` over
//! the orthogonalizer's `X = S1^-1/2`, its floored modes dropped, the
//! paper's "twice multiplying with S^-1/2", which also serves a basis too
//! near singular for a Cholesky solve; `S2⁻¹ B` is `R (R B)` over
//! `R = S2^-1/2`, by the same eigensolve and floor
//! (the caller's, `fb_scf::EIGENVALUE_FLOOR` in the step's call). Both `orth`s are Löwdin's, the same root of the
//! small metric (`k × k`, then `m × m`): a symmetric orthogonalization
//! depends on its columns' scale, so **MINAO's functions are normalized
//! first** (`S12 D` and `D S2 D`, `D = diag(S2)^-1/2`), on the host: the
//! tree never renormalizes a contraction, and PySCF's MINAO, normalized, is
//! what the reference's IAOs are built from.
//!
//! **The overlaps** `S12` and `S2` are blocks of the host overlap
//! ([`fb_integrals_host::s_overlap::overlap_into`]) of the basis and MINAO
//! side by side ([`Minimal`]), which recomputes `S1`'s triangle too: one
//! host integral, no cross-basis one.
//!
//! **The IBOs.** The occupied orbitals over the orthonormal IAOs,
//! `C_IAO = IAOᵀ S1 C`, are lossless since the IAOs span them, and their
//! populations `Q^A_ij = Σ_{r ∈ A} C_IAO,ri C_IAO,rj` are the Mulliken
//! ones over an orthonormal basis, IAO `r` owned by its MINAO function's
//! atom: the Pipek-Mezey launches over `C_IAO` itself as both `C` and `W`
//! localize them unchanged ([`localize_over`](crate::localize_over)), and
//! `C U` is written back.
//!
//! **What the caller hands in.** MINAO resolved by name (the step's
//! `fb_io::basis::resolve_basis("minao")`), the host pool the overlap runs
//! on, and the eigenvalues' inverse square root above the floor
//! (`fb_recipes::inverse_sqrt` at `fb_scf::EIGENVALUE_FLOOR`): this crate
//! takes no edge to `fb-io` or `fb-scf`.

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, BasisStamp};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, PartMut, blas_extent, part_mut,
};
use fb_integrals_host::pool::HostPool;
use fb_recipes::congruence;

use crate::{GPU0, OP_N, OP_T, RIGHT};

/// The eigenvalues' inverse square roots in place, those at or under the
/// caller's floor zero: `fb_recipes::inverse_sqrt` at the floor, as the
/// step hands it in.
pub type InverseSqrt<'f> = &'f dyn Fn(&GpuResources, &mut PartMut<'_, f64>) -> Status;

/// MINAO placed over the run's atoms, and the basis and MINAO side by
/// side for their overlap: built in `mem_budget`, held in the `Output`.
pub struct Minimal {
    /// MINAO over the molecule.
    pub basis: BasisSet,
    union: BasisSet,
}

impl Minimal {
    /// MINAO (`stamp`, as read by name) over `molecule`,
    /// primitive-normalized as the run's `basis` is, beside it for their
    /// overlap, at `n_alpha` occupied orbitals, for the caller `table`,
    /// which its refusals name (`[scf.population]`).
    ///
    /// # Errors
    /// `Unsupported`, naming `table` and the first element MINAO does not
    /// carry (potassium, and everything past krypton), or with more
    /// occupied orbitals than MINAO functions; `stamp`'s placement's.
    pub fn new(
        stamp: BasisStamp,
        molecule: &Molecule,
        basis: &BasisSet,
        n_alpha: usize,
        table: &str,
    ) -> Result<Minimal> {
        let stamp = stamp.primitive_normalized();
        for atom in molecule.atoms() {
            let z = fb_basis::molecule::nuclear_charge(atom);
            if stamp.shells_for(z).is_none() {
                return Err(Error::unsupported(format!(
                    "{table}: MINAO carries no {} (Z = {z}), so its intrinsic atomic orbitals \
                     cannot be built",
                    atom.element.symbol()
                )));
            }
        }
        let minao = stamp.place(molecule)?;
        let m = minao.nao_sphe() as usize;
        if n_alpha > m {
            return Err(Error::unsupported(format!(
                "{table}: {n_alpha} occupied orbitals, more than MINAO's {m} functions span"
            )));
        }
        let shells = basis.shells().iter().chain(minao.shells());
        let union = BasisSet::new(shells.cloned().collect());
        Ok(Minimal {
            basis: minao,
            union,
        })
    }

    /// MINAO's functions, `m`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.basis.nao_sphe() as usize
    }
}

/// The IAOs' tenants at `n` AOs, `m` MINAO functions, `k` occupied
/// columns and `lwork`, the eigensolve's work at `k` and `m`, appended to
/// `dev` and `pin` after the blocks'.
pub struct IaoSpans {
    /// The IAOs, `n × m`.
    iao: Span<f64>,
    /// `C_IAO`, `m × k`.
    c_iao: Span<f64>,
    s12: Span<f64>,
    s2: Span<f64>,
    p12: Span<f64>,
    a: Span<f64>,
    wide: Span<f64>,
    tilde: Span<f64>,
    sc: Span<f64>,
    narrow: Span<f64>,
    x: Span<f64>,
    e: Span<f64>,
    f: Span<f64>,
    of: Span<f64>,
    o: Span<f64>,
    r2: Span<f64>,
    vectors: Span<f64>,
    values: Span<f64>,
    scaled: Span<f64>,
    root: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    h_triangle: Span<f64>,
    h_s12: Span<f64>,
    h_s2: Span<f64>,
    h_info: Span<i32>,
}

/// The eigensolves: `S2`'s, then the two Löwdin metrics'.
const SOLVES: usize = 3;

/// The IAO layout (the module doc's), appended to `dev` and `pin`.
pub fn iao_layout(
    dev: &mut Layout,
    pin: &mut Layout,
    (n, m, k): (usize, usize, usize),
    lwork: usize,
) -> IaoSpans {
    let (nm, nk, mk, mm) = (n * m, n * k, m * k, m * m);
    IaoSpans {
        iao: dev.span(nm),
        c_iao: dev.span(mk),
        s12: dev.span(nm),
        s2: dev.span(mm),
        p12: dev.span(nm),
        a: dev.span(nm),
        wide: dev.span(nm),
        tilde: dev.span(nk),
        sc: dev.span(nk),
        narrow: dev.span(nk),
        x: dev.span(mk),
        e: dev.span(mk),
        f: dev.span(mk),
        of: dev.span(mk),
        o: dev.span(k * k),
        r2: dev.span(mm),
        vectors: dev.span(mm),
        values: dev.span(m),
        scaled: dev.span(mm),
        root: dev.span(mm),
        work: dev.span(lwork),
        info: dev.span(SOLVES),
        h_triangle: pin.span(lower_index(n + m, 0)),
        h_s12: pin.span(nm),
        h_s2: pin.span(mm),
        h_info: pin.span(SOLVES),
    }
}

/// The eigensolve's scratch, `r × r` at most `m`.
// Not `fb_recipes::symmetric`: its solves run at two orders, their flags read once after the last.
struct Eigen<'l> {
    vectors: DeviceScratch<'l, f64>,
    values: DeviceScratch<'l, f64>,
    scaled: DeviceScratch<'l, f64>,
    root: DeviceScratch<'l, f64>,
    work: DeviceScratch<'l, f64>,
    info: DeviceScratch<'l, i32>,
}

impl Eigen<'_> {
    /// `root = M^-1/2` of the `r × r` symmetric `M` in `vectors`, its
    /// eigenvalues at or under the floor dropped; the solver's flag into
    /// `info[solve]`.
    fn inverse_root(
        &mut self,
        gpu: &GpuResources,
        inverse_sqrt: InverseSqrt<'_>,
        r: usize,
        solve: usize,
    ) -> Status {
        let ri = blas_extent("r", r)?;
        let (mut vectors, mut values) = (
            part_mut(&mut self.vectors, 0, r * r),
            part_mut(&mut self.values, 0, r),
        );
        let mut info = part_mut(&mut self.info, solve, 1);
        gpu.syevd(r, &mut vectors, &mut values, &mut self.work, &mut info)?;
        inverse_sqrt(gpu, &mut values)?;
        let mut scaled = part_mut(&mut self.scaled, 0, r * r);
        gpu.dgmm(RIGHT, ri, ri, &vectors, ri, &values, &mut scaled, ri)?;
        let mut root = part_mut(&mut self.root, 0, r * r);
        gpu.gemm(
            OP_N, OP_T, ri, ri, ri, 1.0, &scaled, ri, &vectors, ri, 0.0, &mut root, ri,
        )
    }

    /// `x ← x (xᵀ S x)^-1/2`, Löwdin's, over the `n × r` `x`, `sx` and
    /// `out` `n × r` scratch.
    #[expect(clippy::too_many_arguments, reason = "the operands and their scratch")]
    fn lowdin(
        &mut self,
        (gpu, inverse_sqrt): (&GpuResources, InverseSqrt<'_>),
        (n, r): (usize, usize),
        s: &impl DeviceSlice<f64>,
        x: &mut impl DeviceSliceMut<f64>,
        sx: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
        solve: usize,
    ) -> Status {
        let (ni, ri) = (blas_extent("n", n)?, blas_extent("r", r)?);
        let mut m = part_mut(&mut self.vectors, 0, r * r);
        let (x_t, x_n) = ((OP_T, &*x), (OP_N, &*x));
        congruence(gpu, (r, n, n, r), x_t, s, x_n, (1.0, 0.0), sx, &mut m)?;
        self.inverse_root(gpu, inverse_sqrt, r, solve)?;
        let root = part_mut(&mut self.root, 0, r * r);
        gpu.gemm(
            OP_N, OP_N, ni, ri, ri, 1.0, &*x, ni, &root, ri, 0.0, out, ni,
        )?;
        gpu.stream().copy_device(x, &*out)
    }
}

/// The IAOs of the `k` occupied columns `c` (`n × k`), `n × m`, and
/// `C_IAO = IAOᵀ S c` (`m × k`), returned in that order, on gpu0's stream.
///
/// The module
/// doc's construction over the overlap `s` and the orthogonalizer's `x`,
/// MINAO's overlap on `pool`, each inverse root's eigenvalues through
/// `inverse_sqrt`.
///
/// # Errors
/// An enqueue's or a copy's failure; `Numerical` for a MINAO function of
/// no norm, or an eigensolve that did not converge.
#[expect(clippy::too_many_arguments, reason = "the construction's operands")]
#[expect(clippy::too_many_lines, reason = "one construction, gemm by gemm")]
pub fn intrinsic_atomic_orbitals<'l>(
    (gpu, inverse_sqrt): (&GpuResources, InverseSqrt<'_>),
    pool: &HostPool,
    scratch: &'l Lease<'_>,
    spans: IaoSpans,
    minimal: &Minimal,
    (s, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    c: &impl DeviceSlice<f64>,
    (n, k): (usize, usize),
) -> Result<(DeviceScratch<'l, f64>, DeviceScratch<'l, f64>)> {
    let m = minimal.n();
    let (ni, mi, ki) = (
        blas_extent("n", n)?,
        blas_extent("m", m)?,
        blas_extent("k", k)?,
    );
    let dev = |span| scratch.device(GPU0, span);

    // S12 and S2, MINAO's functions normalized, from the overlap of the
    // two bases side by side: S12's (μ, r) is the triangle's (n + r, μ).
    let mut triangle = scratch.pinned(GPU0, spans.h_triangle);
    pool.install(|| {
        fb_integrals_host::s_overlap::overlap_into(&minimal.union, &mut triangle);
    });
    let norm = |r: usize| triangle[lower_index(n + r, n + r)];
    if let Some(r) = (0..m).find(|&r| norm(r).is_nan() || norm(r) <= 0.0) {
        return Err(Error::numerical(format!(
            "localization: MINAO function {r} has norm {}",
            norm(r)
        )));
    }
    let (mut h_s12, mut h_s2) = (
        scratch.pinned(GPU0, spans.h_s12),
        scratch.pinned(GPU0, spans.h_s2),
    );
    for r in 0..m {
        let d = norm(r).sqrt().recip();
        for mu in 0..n {
            h_s12[mu + n * r] = triangle[lower_index(n + r, mu)] * d;
        }
        for q in 0..m {
            let (hi, lo) = (q.max(r), q.min(r));
            h_s2[q + m * r] = triangle[lower_index(n + hi, n + lo)] * d * norm(q).sqrt().recip();
        }
    }
    let (mut s12, mut s2) = (dev(spans.s12), dev(spans.s2));
    // Each `Pending` is dropped: its pinned end is a tenant of the lease,
    // carved until the lease drops after the wrapper's step-end sync.
    drop(gpu.stream().upload(&mut s12, h_s12)?);
    drop(gpu.stream().upload(&mut s2, h_s2)?);

    let mut eigen = Eigen {
        vectors: dev(spans.vectors),
        values: dev(spans.values),
        scaled: dev(spans.scaled),
        root: dev(spans.root),
        work: dev(spans.work),
        info: scratch.device(GPU0, spans.info),
    };
    // R = S2^-1/2.
    let mut r2 = dev(spans.r2);
    gpu.stream().copy_device(&mut eigen.vectors, &s2)?;
    eigen.inverse_root(gpu, inverse_sqrt, m, 0)?;
    gpu.stream().copy_device(&mut r2, &eigen.root)?;

    // P12 = X (X S12).
    let (mut p12, mut wide) = (dev(spans.p12), dev(spans.wide));
    gpu.gemm(
        OP_N, OP_N, ni, mi, ni, 1.0, x, ni, &s12, ni, 0.0, &mut wide, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, mi, ni, 1.0, x, ni, &wide, ni, 0.0, &mut p12, ni,
    )?;

    // C~ = orth(X X S12 R R S12ᵀ C).
    let (mut xm, mut e) = (dev(spans.x), dev(spans.e));
    let (mut tilde, mut sc, mut narrow) = (dev(spans.tilde), dev(spans.sc), dev(spans.narrow));
    gpu.gemm(
        OP_T, OP_N, mi, ki, ni, 1.0, &s12, ni, c, ni, 0.0, &mut e, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, ki, mi, 1.0, &r2, mi, &e, mi, 0.0, &mut xm, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, ki, mi, 1.0, &r2, mi, &xm, mi, 0.0, &mut e, mi,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        ki,
        mi,
        1.0,
        &s12,
        ni,
        &e,
        mi,
        0.0,
        &mut narrow,
        ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, ki, ni, 1.0, x, ni, &narrow, ni, 0.0, &mut sc, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, ki, ni, 1.0, x, ni, &sc, ni, 0.0, &mut tilde, ni,
    )?;
    eigen.lowdin(
        (gpu, inverse_sqrt),
        (n, k),
        s,
        &mut tilde,
        &mut sc,
        &mut narrow,
        1,
    )?;

    // A = P12 − C E − C~ F + 2 C O F.
    let (mut f, mut o, mut of) = (dev(spans.f), dev(spans.o), dev(spans.of));
    gpu.gemm(OP_N, OP_N, ni, ki, ni, 1.0, s, ni, c, ni, 0.0, &mut sc, ni)?;
    gpu.gemm(
        OP_T, OP_N, ki, mi, ni, 1.0, c, ni, &s12, ni, 0.0, &mut e, ki,
    )?;
    gpu.gemm(
        OP_T, OP_N, ki, mi, ni, 1.0, &tilde, ni, &s12, ni, 0.0, &mut f, ki,
    )?;
    gpu.gemm(
        OP_T, OP_N, ki, ki, ni, 1.0, &sc, ni, &tilde, ni, 0.0, &mut o, ki,
    )?;
    gpu.gemm(
        OP_N, OP_N, ki, mi, ki, 1.0, &o, ki, &f, ki, 0.0, &mut of, ki,
    )?;
    let mut a = dev(spans.a);
    gpu.stream().copy_device(&mut a, &p12)?;
    gpu.gemm(OP_N, OP_N, ni, mi, ki, -1.0, c, ni, &e, ki, 1.0, &mut a, ni)?;
    gpu.gemm(
        OP_N, OP_N, ni, mi, ki, -1.0, &tilde, ni, &f, ki, 1.0, &mut a, ni,
    )?;
    gpu.gemm(OP_N, OP_N, ni, mi, ki, 2.0, c, ni, &of, ki, 1.0, &mut a, ni)?;

    // The IAOs, A orthonormalized under S, and C_IAO = IAOᵀ (S C), S C
    // still in sc.
    let mut iao = dev(spans.iao);
    eigen.lowdin(
        (gpu, inverse_sqrt),
        (n, m),
        s,
        &mut a,
        &mut wide,
        &mut iao,
        2,
    )?;
    let mut c_iao = dev(spans.c_iao);
    gpu.gemm(
        OP_T, OP_N, mi, ki, ni, 1.0, &iao, ni, &sc, ni, 0.0, &mut c_iao, mi,
    )?;

    // The three solvers' flags, after the last enqueue.
    let read = gpu
        .stream()
        .download(scratch.pinned(GPU0, spans.h_info), &eigen.info)?;
    let flags = solver_flag!(read)?;
    if let Some(flag) = flags.iter().find(|&&f| f != 0) {
        return Err(Error::numerical(format!(
            "localization: an IAO eigensolve's info = {flag}"
        )));
    }
    Ok((iao, c_iao))
}
