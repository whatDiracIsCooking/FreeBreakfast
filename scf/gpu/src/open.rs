//! The open shell's part of the loop ([`Loop`](crate::Loop)): ROHF at
//! `n_alpha > n_beta`, what it changes in the closed shell's iteration
//! (the C++ loop's open-shell steps, ported).
//!
//! **Two densities, one J/K call.** The carried orbitals C give the spin
//! densities `Da = Ca Caᵀ` and `Db = Cb Cbᵀ`, `Ca` C's first `n_alpha`
//! columns and `Cb` its first `n_beta`, and `D = Da + Db`. A pass is given
//! both factors at once ([`EriManager::build_jk`]), each as the
//! `D = 2 C Cᵀ` of [`Density::Occupied`], so its J and K are those of
//! `2 Da` and `2 Db`: `J(D) = (J₀ + J₁)/2` and `K(Da) = K₀/2`. With no beta
//! electron the pass is given `Ca` alone and `K(Db) = 0`. A fresh run's
//! first pass is the guess's factor once, the guess carrying no spin:
//! `Da = Db = D/2`, as PySCF's ROHF splits it, so both spin K are its K.
//! A guess from orbitals carries its C, and that run's first pass is C's
//! two spins', as a replay's.
//!
//! **One iteration**, in place of the closed shell's F and energy:
//!
//! ```text
//! Fa = H + J - K(Da)        Fb = H + J - K(Db)
//! E  = tr(D H + Da Fa + Db Fb)/2 + E_nuc
//! F  = A + Aᵀ,  A = Pcᵀ Fc Pc/2 + Poᵀ Fo Po/2 + Pvᵀ Fc Pv/2
//!                 + Poᵀ Fb Pc + Poᵀ Fa Pv + Pvᵀ Fc Pc
//! ```
//!
//! with `Fc = (Fa + Fb)/2`, `Fo = (1 - w) Fa + w Fb` at
//! [`OPEN_BLOCK_BETA_WEIGHT`], and the projectors `Pc = Db S`,
//! `Po = (Da - Db) S`, `Pv = I - Da S`: the Roothaan effective Fock matrix,
//! PySCF's `get_roothaan_fock` but for its open-open block. The residual,
//! the DIIS step and the Roothaan step are the closed shell's on this F
//! and `D`, and the Roothaan step's orbitals give the next `Da`, `Db` and
//! `D`.
//!
//! **The published orbitals** are those of F as built, its open columns
//! `[n_beta, n_alpha)` rotated among themselves to diagonalize Fc there,
//! their energies Fc's eigenvalues in that block (the C++
//! `canonicalize_open`). At convergence F is block-diagonal across the
//! occupation classes to the residual, and PySCF's own Roothaan matrix
//! differs from it in the open-open block alone, so the energies are
//! PySCF's ROHF `mo_energy` class by class, to first order in the
//! residual; the rotation leaves `D`. Keeping PySCF's own matrix's orbitals
//! instead when their energies ascend would be a choice the step's one
//! host read after its last enqueue cannot make; the two sets differ by the
//! convergence error alone. The effective Fock matrix the loop publishes
//! (the `fock` [`Loop::carve`](crate::Loop::carve) is given) is PySCF's, `w = 1/2`, at the densities of the last build.
//!
//! [`EriManager::build_jk`]: fb_integrals::df_eri::EriManager::build_jk
//! [`Density::Occupied`]: fb_integrals::df_eri::Density::Occupied

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_operation,
};
use fb_recipes::congruence;

use crate::{OP_N, OP_T, blas_dims};

/// The C++ `kOpenBlockBetaWeight`: the open-open block of the Roothaan
/// matrix the loop iterates on is `Fo = (1 - w) Fa + w Fb` at this `w`,
/// not PySCF's `Fc = (Fa + Fb)/2`. Where the open eigenvalues sit against
/// the core and virtual ones is the Roothaan step's estimate of the
/// energy's curvature along a core-open rotation (a beta electron moving,
/// coupled through Fb) and an open-virtual one (an alpha electron, through
/// Fa). On a localized hole `Fc` puts the open orbital below doubly
/// occupied ones (glycylglycine⁺ in STO-3G), so the minimum is no aufbau
/// state of PySCF's matrix and the iteration moves the hole; `w = 1` inverts the open-virtual gap instead (NO,
/// CH₂/cc-pVTZ). Over twenty open shells in PySCF, 0.7 and 0.8 reach
/// every minimum; 3/4 is the middle. The minimum, the energy and the
/// residual do not read the diagonal blocks.
const OPEN_BLOCK_BETA_WEIGHT: f64 = 0.75;

/// The open shell's tenants of the loop's layout, after the closed
/// shell's.
///
/// They are the spin Fock matrices and densities, the second density's J
/// and K, the identity, and the published orbitals' open block. A caller
/// forming spin densities from orbitals outside the loop lays them out in
/// its own scratch the same way.
pub struct OpenSpans {
    fa: Span<f64>,
    fb: Span<f64>,
    da: Span<f64>,
    db: Span<f64>,
    j2: Span<f64>,
    k2: Span<f64>,
    identity: Span<f64>,
    c_open: Span<f64>,
    fc_c_open: Span<f64>,
    block: Span<f64>,
    w: Span<f64>,
    info: Span<i32>,
}

impl OpenSpans {
    /// The spans at `n` AOs and `m` singly occupied orbitals, placed after
    /// what `dev` already holds.
    #[must_use]
    pub fn new(dev: &mut Layout, n: usize, m: usize) -> Self {
        let n2 = n * n;
        Self {
            fa: dev.span(n2),
            fb: dev.span(n2),
            da: dev.span(n2),
            db: dev.span(n2),
            j2: dev.span(n2),
            k2: dev.span(n2),
            identity: dev.span(n2),
            c_open: dev.span(n * m),
            fc_c_open: dev.span(n * m),
            block: dev.span(m * m),
            w: dev.span(m),
            info: dev.span(1),
        }
    }
}

/// The open shell's tenants, carved: what [`spin_densities`] writes the
/// spin densities into.
pub struct Open<'l> {
    pub(crate) fa: DeviceScratch<'l, f64>,
    pub(crate) fb: DeviceScratch<'l, f64>,
    pub(crate) da: DeviceScratch<'l, f64>,
    pub(crate) db: DeviceScratch<'l, f64>,
    pub(crate) j2: DeviceScratch<'l, f64>,
    pub(crate) k2: DeviceScratch<'l, f64>,
    pub(crate) identity: DeviceScratch<'l, f64>,
    pub(crate) c_open: DeviceScratch<'l, f64>,
    pub(crate) fc_c_open: DeviceScratch<'l, f64>,
    pub(crate) block: DeviceScratch<'l, f64>,
    pub(crate) w: DeviceScratch<'l, f64>,
    pub(crate) info: DeviceScratch<'l, i32>,
}

impl<'l> Open<'l> {
    /// Carve `spans` from `gpu`'s lease and write the `n × n` identity on
    /// `gpu`'s stream, where every later read of it is.
    ///
    /// # Errors
    /// The identity's launch.
    pub fn carve(
        gpu: &GpuResources,
        scratch: &'l Lease<'_>,
        spans: OpenSpans,
        n: usize,
    ) -> fb_core::error_handling::Result<Self> {
        let g = gpu.gpu();
        let dev = |span| scratch.device(g, span);
        let mut identity = dev(spans.identity);
        fb_recipes::identity(gpu, n, &mut identity)?;
        Ok(Open {
            fa: dev(spans.fa),
            fb: dev(spans.fb),
            da: dev(spans.da),
            db: dev(spans.db),
            j2: dev(spans.j2),
            k2: dev(spans.k2),
            identity,
            c_open: dev(spans.c_open),
            fc_c_open: dev(spans.fc_c_open),
            block: dev(spans.block),
            w: dev(spans.w),
            info: scratch.device(g, spans.info),
        })
    }
}

/// What a J/K call was given, and so what its sums are.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    /// One factor of the spinless D, both spins': `Fa - H = Fb - H = J₀ -
    /// K₀/2`, one sum.
    Spinless,
    /// `Ca` alone, no beta electron: `Fa - H = (J₀ - K₀)/2`, `Fb - H =
    /// J₀/2`.
    Alpha,
    /// `Ca` and `Cb`: `Fa - H = (J₀ + J₁ - K₀)/2`, `Fb - H = (J₀ + J₁ -
    /// K₁)/2`.
    Both,
}

/// What [`spin_fock`] reads beside the spin densities: H, a pass's sums
/// and D.
pub(crate) struct PassSums<'a, H, G, D> {
    pub(crate) h: &'a H,
    /// The two-electron part of `Fa`, and after [`Pass::Spinless`] of `Fb`
    /// too.
    pub(crate) ga: &'a G,
    /// The two-electron part of `Fb` after any other pass.
    pub(crate) gb: &'a G,
    pub(crate) d: &'a D,
}

/// `Fa` and `Fb` into `o.fa` and `o.fb` from the pass's sums `b`, and
/// `tr(D H + Da Fa + Db Fb)/2` into `energy[0]`, on the GPU's stream.
pub(crate) fn spin_fock<H, G, D>(
    gpu: &GpuResources,
    n: usize,
    pass: Pass,
    b: PassSums<'_, H, G, D>,
    o: &mut Open<'_>,
    energy: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: DeviceSlice<f64>,
    G: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let PassSums { h, ga, gb, d } = b;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let (ni, n2i) = (n as i32, (n * n) as i32);
    gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, ga, ni, &mut o.fa, ni)?;
    match pass {
        Pass::Spinless => gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, ga, ni, &mut o.fb, ni)?,
        Pass::Alpha | Pass::Both => {
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, gb, ni, &mut o.fb, ni)?;
        }
    }
    // vec(M)ᵀ vec(D) for each of the three, accumulated.
    gpu.gemv(OP_T, n2i, 1, 0.5, h, n2i, d, 0.0, energy)?;
    gpu.gemv(OP_T, n2i, 1, 0.5, &o.fa, n2i, &o.da, 1.0, energy)?;
    gpu.gemv(OP_T, n2i, 1, 0.5, &o.fb, n2i, &o.db, 1.0, energy)
}

/// The Roothaan matrix's seven `n²` scratch matrices, named for what they
/// hold once [`roothaan_fock`] has run.
pub(crate) struct RoothaanScratch<'a, M> {
    /// Fc, read again by the published orbitals' open block.
    pub(crate) fc: &'a mut M,
    pub(crate) fo_half: &'a mut M,
    pub(crate) pc: &'a mut M,
    /// Po, read again by PySCF's matrix.
    pub(crate) po: &'a mut M,
    pub(crate) pv: &'a mut M,
    pub(crate) a: &'a mut M,
    pub(crate) work: &'a mut M,
}

/// The Roothaan effective Fock matrix of `Fa` and `Fb` at the densities
/// `Da` and `Db` (`spin`, with the identity), its open block at
/// [`OPEN_BLOCK_BETA_WEIGHT`], into `f`, symmetric bit for bit (`A + Aᵀ`),
/// which the residual's one product needs.
pub(crate) fn roothaan_fock<'a, M: DeviceSliceMut<f64> + 'a, S: DeviceSlice<f64>>(
    gpu: &GpuResources,
    n: usize,
    s: &impl DeviceSlice<f64>,
    spin: [&S; 5],
    mut r: RoothaanScratch<'a, M>,
    f: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let ni = n as i32;
    projectors(gpu, ni, s, spin, &mut r)?;
    core_and_virtual_terms(gpu, ni, &mut r)?;
    open_terms(gpu, ni, spin, &mut r)?;
    // A + Aᵀ is symmetric bit for bit.
    gpu.geam(OP_N, OP_T, ni, ni, 1.0, &*r.a, ni, 1.0, &*r.a, ni, f, ni)
}

/// `Fc`, `Fo/2` and the projectors `Pc`, `Po` and `Pv` into their tenants
/// of `r`, each call following the one before on the stream.
fn projectors<M: DeviceSliceMut<f64>, S: DeviceSlice<f64>>(
    gpu: &GpuResources,
    ni: i32,
    s: &impl DeviceSlice<f64>,
    [fa, fb, da, db, identity]: [&S; 5],
    r: &mut RoothaanScratch<'_, M>,
) -> Status {
    let w = OPEN_BLOCK_BETA_WEIGHT;
    gpu.geam(OP_N, OP_N, ni, ni, 0.5, fa, ni, 0.5, fb, ni, &mut *r.fc, ni)?;
    gpu.geam(
        OP_N,
        OP_N,
        ni,
        ni,
        0.5 * (1.0 - w),
        fa,
        ni,
        0.5 * w,
        fb,
        ni,
        &mut *r.fo_half,
        ni,
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: db,
            y: s,
            beta: 0.0,
            z: &mut *r.pc,
        },
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        ni,
        ni,
        1.0,
        da,
        ni,
        -1.0,
        db,
        ni,
        &mut *r.work,
        ni,
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: &*r.work,
            y: s,
            beta: 0.0,
            z: &mut *r.po,
        },
    )?;
    gpu.stream().copy_device(&mut *r.pv, identity)?;
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: -1.0,
            x: da,
            y: s,
            beta: 1.0,
            z: &mut *r.pv,
        },
    )
}

/// The terms of A with no Po, into `r.a`: `Pcᵀ Fc Pc/2 + Pvᵀ Fc Pc +
/// Pvᵀ Fc Pv/2`.
fn core_and_virtual_terms<M: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    ni: i32,
    r: &mut RoothaanScratch<'_, M>,
) -> Status {
    // Fc Pc: A = Pcᵀ (Fc Pc)/2 + Pvᵀ (Fc Pc).
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: &*r.fc,
            y: &*r.pc,
            beta: 0.0,
            z: &mut *r.work,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_T,
            alpha: 0.5,
            x: &*r.pc,
            y: &*r.work,
            beta: 0.0,
            z: &mut *r.a,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_T,
            alpha: 1.0,
            x: &*r.pv,
            y: &*r.work,
            beta: 1.0,
            z: &mut *r.a,
        },
    )?;
    // Fc Pv: A += Pvᵀ (Fc Pv)/2.
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: &*r.fc,
            y: &*r.pv,
            beta: 0.0,
            z: &mut *r.work,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_T,
            alpha: 0.5,
            x: &*r.pv,
            y: &*r.work,
            beta: 1.0,
            z: &mut *r.a,
        },
    )
}

/// Every term of A with Po on the left, added to `r.a`: `Poᵀ (Fo Po/2 +
/// Fb Pc + Fa Pv)`.
fn open_terms<M: DeviceSliceMut<f64>, S: DeviceSlice<f64>>(
    gpu: &GpuResources,
    ni: i32,
    [fa, fb, ..]: [&S; 5],
    r: &mut RoothaanScratch<'_, M>,
) -> Status {
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: &*r.fo_half,
            y: &*r.po,
            beta: 0.0,
            z: &mut *r.work,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: fb,
            y: &*r.pc,
            beta: 1.0,
            z: &mut *r.work,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_N,
            alpha: 1.0,
            x: fa,
            y: &*r.pv,
            beta: 1.0,
            z: &mut *r.work,
        },
    )?;
    square(
        gpu,
        ni,
        Product {
            op: OP_T,
            alpha: 1.0,
            x: &*r.po,
            y: &*r.work,
            beta: 1.0,
            z: &mut *r.a,
        },
    )
}

/// One product of the Roothaan matrix, `z = alpha op(x) y + beta z`.
struct Product<'a, X, Y, Z> {
    op: wwr_blas_operation,
    alpha: f64,
    x: &'a X,
    y: &'a Y,
    beta: f64,
    z: &'a mut Z,
}

/// The product `p` for `n × n` matrices, `p.op` the transpose or not: the
/// Roothaan matrix's one shape of product.
fn square<X, Y, Z>(gpu: &GpuResources, n: i32, p: Product<'_, X, Y, Z>) -> Status
where
    X: DeviceSlice<f64>,
    Y: DeviceSlice<f64>,
    Z: DeviceSliceMut<f64>,
{
    gpu.gemm(p.op, OP_N, n, n, n, p.alpha, p.x, n, p.y, n, p.beta, p.z, n)
}

/// PySCF's matrix's operands beside the spin Fock matrices.
pub(crate) struct PyscfFock<'a, F, P, T, O> {
    /// The iterated Roothaan matrix.
    pub(crate) f: &'a F,
    /// Po at the densities `f` was built at.
    pub(crate) po: &'a P,
    pub(crate) t1: &'a mut T,
    pub(crate) t2: &'a mut T,
    pub(crate) out: &'a mut O,
}

/// PySCF's Roothaan matrix, `w = 1/2`, from the iterated one `f` built at
/// the same densities: they differ by `G + Gᵀ`, `G = Poᵀ (Fa - Fb)/8 Po`,
/// the open block's term at the two weights. Into `out`, symmetric bit for
/// bit; `t1` and `t2` scratch.
pub(crate) fn pyscf_fock<F, P, T, O>(
    gpu: &GpuResources,
    n: usize,
    o: &Open<'_>,
    p: PyscfFock<'_, F, P, T, O>,
) -> Status
where
    F: DeviceSlice<f64>,
    P: DeviceSlice<f64>,
    T: DeviceSliceMut<f64>,
    O: DeviceSliceMut<f64>,
{
    let PyscfFock { f, po, t1, t2, out } = p;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let ni = n as i32;
    let eighth = 0.5 * (0.5 - (1.0 - OPEN_BLOCK_BETA_WEIGHT));
    // (Fa - Fb)/8, its Po, Poᵀ of that: G; G + Gᵀ, then F + it. Not
    // `fb_recipes::congruence`: G is formed in place of its own operand.
    gpu.geam(
        OP_N, OP_N, ni, ni, eighth, &o.fa, ni, -eighth, &o.fb, ni, t1, ni,
    )?;
    gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*t1, ni, po, ni, 0.0, t2, ni)?;
    gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, po, ni, &*t2, ni, 0.0, t1, ni)?;
    gpu.geam(OP_N, OP_T, ni, ni, 1.0, &*t1, ni, 1.0, &*t1, ni, t2, ni)?;
    gpu.geam(OP_N, OP_N, ni, ni, 1.0, f, ni, 1.0, &*t2, ni, out, ni)
}

/// A shell's occupations.
#[derive(Clone, Copy, Debug)]
pub struct Occupations {
    /// The orbitals, and the AOs.
    pub n: usize,
    /// The alpha electrons.
    pub alpha: usize,
    /// The beta electrons.
    pub beta: usize,
}

/// `Da = Ca Caᵀ` and `Db = Cb Cbᵀ` into `o.da` and `o.db` from C's first
/// `occ.alpha` and `occ.beta` columns, and `D = Da + Db` into `d`.
///
/// With no
/// beta electron `Db = 0`. The loop's, and the one a caller forms an open
/// shell's density from orbitals by.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's `i32`;
/// an enqueue's failure.
pub fn spin_densities(
    gpu: &GpuResources,
    occ: Occupations,
    c: &impl DeviceSlice<f64>,
    o: &mut Open<'_>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n_beta = occ.beta;
    let [ni, na, nb] = blas_dims([occ.n, occ.alpha, n_beta])?;
    gpu.gemm(
        OP_N, OP_T, ni, ni, na, 1.0, c, ni, c, ni, 0.0, &mut o.da, ni,
    )?;
    if n_beta == 0 {
        gpu.stream().zero(&mut o.db)?;
    } else {
        gpu.gemm(
            OP_N, OP_T, ni, ni, nb, 1.0, c, ni, c, ni, 0.0, &mut o.db, ni,
        )?;
    }
    gpu.geam(OP_N, OP_N, ni, ni, 1.0, &o.da, ni, 1.0, &o.db, ni, d, ni)
}

/// The published orbitals' open block's operands beside the open shell's
/// tenants.
pub(crate) struct OpenBlock<'a, F, W, C, E> {
    pub(crate) n_alpha: usize,
    pub(crate) n_beta: usize,
    pub(crate) fc: &'a F,
    /// The eigensolve's workspace.
    pub(crate) work: &'a mut W,
    pub(crate) c: &'a mut C,
    pub(crate) epsilon: &'a mut E,
}

/// The open columns `[n_beta, n_alpha)` of `b.c` rotated among themselves
/// to diagonalize `b.fc` there, and their energies in `b.epsilon` replaced
/// by its eigenvalues.
///
/// `C_oᵀ Fc C_o = U diag(w) Uᵀ` by syevd at `m` into `o.block` and `o.w`,
/// its flag into `o.info`, then `C_o U` and `w` into place (the C++
/// `canonicalize_open`).
pub(crate) fn canonical_open<F, W, C, E>(
    gpu: &GpuResources,
    n: usize,
    o: &mut Open<'_>,
    b: OpenBlock<'_, F, W, C, E>,
) -> Status
where
    F: DeviceSlice<f64>,
    W: DeviceSliceMut<f64>,
    C: DeviceSliceMut<f64>,
    E: DeviceSliceMut<f64>,
{
    let OpenBlock {
        n_alpha,
        n_beta,
        fc,
        work,
        c,
        epsilon,
    } = b;
    let m = n_alpha - n_beta;
    let [ni, mi] = blas_dims([n, m])?;
    gpu.stream()
        .copy_device(&mut o.c_open, &part(&*c, n * n_beta, n * m))?;
    congruence(
        gpu,
        (m, n, n, m),
        (OP_T, &o.c_open),
        fc,
        (OP_N, &o.c_open),
        (1.0, 0.0),
        &mut o.fc_c_open,
        &mut o.block,
    )?;
    // Not `fb_recipes::symmetric`'s `generalized`, which reads the flag at once.
    gpu.syevd(m, &mut o.block, &mut o.w, work, &mut o.info)?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        mi,
        mi,
        1.0,
        &o.c_open,
        ni,
        &o.block,
        mi,
        0.0,
        &mut part_mut(c, n * n_beta, n * m),
        ni,
    )?;
    gpu.stream()
        .copy_device(&mut part_mut(epsilon, n_beta, m), &o.w)
}
