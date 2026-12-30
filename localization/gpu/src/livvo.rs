//! The localized intrinsic valence virtual orbitals of
//! `[scf.localization] livvo = true`, in either mode, the port of
//! `cpp-final:src/localization/livvo`.
//!
//! The method is Derricotte and Evangelista's, J. Chem. Theory Comput.
//! 13, 5984 (2017). The orbitals are the part of the IAOs' span
//! ([`iao`](crate::iao)) orthogonal to every occupied column, `v = m −
//! n_alpha` virtual orbitals of valence character, localized over the
//! IAOs' populations at Knizia's exponent 4 whatever the occupied
//! orbitals' exponent, as the C++ step does. With `C_IAO = IAOᵀ S C_occ`
//! (`m × n_alpha`), `C_vir` the SCF's columns `[n_alpha, n_ao)` and
//! `ε_vir` their energies,
//!
//! ```text
//! P = C_IAO C_IAOᵀ,   P U = U diag(w), w ascending      (m × m)
//! V = IAO U_0,        U_0 = U's first v columns (w = 0)
//! G = Yᵀ diag(ε_vir) Y = Vᵀ F V,   Y = C_virᵀ S V       (v × v)
//! G W = W diag(ε_v),  V' = V W,    V'_IAO = U_0 W
//! ```
//!
//! **The VVOs are a null space.** P's eigenvalues are `n_alpha` ones and
//! `v` zeros, so the solver separates the two blocks cleanly, and the
//! zero block is the occupied orbitals' orthonormal complement over the
//! orthonormal IAOs: the paper's eqs 3–5 without its SVD. Over the IAOs,
//! V's coefficients are `U_0` itself (`IAOᵀ S IAO = I`), so its
//! populations need no product.
//!
//! **They diagonalize F within their span.** The complement fixes V only
//! up to a rotation among its own columns; W picks the one in which
//! `Vᵀ F V` is diagonal. V lies in the virtual space, where the SCF's C
//! diagonalizes the Fock matrix its last Roothaan step solved (an open
//! shell's effective one), so `Vᵀ F V` is G, read off the virtual columns
//! with no product over F. The sweeps' key,
//! `Uᵀ diag(ε_v) U` ([`localize_over`]), is then each LIVVO's `⟨l|F|l⟩`,
//! and the LIVVOs come out ascending in it.
//!
//! **What they say about the virtuals** (the C++ step's
//! `valence_character` and `livvo_bonds`). Each canonical virtual's
//! valence character, the paper's eqs 11–12,
//!
//! ```text
//! t_val,a = Σ_l (C_virᵀ S L)²_al = Σ_l Y²_al
//! ```
//!
//! its squared projection on the LIVVOs' span, which V spans too, so it
//! is Y's row norms, read with the eigensolves' flags: each is in
//! `[0, 1]` and they sum to `v`, the LIVVOs lying in the virtual space.
//! Each LIVVO's IAO population on each atom, split by the angular
//! momentum of the MINAO function behind each IAO, `Σ_{r ∈ A, l_r = l}
//! (L_IAO)²_r`, is read off `L_IAO = V'_IAO U`, which the sweeps carry
//! as `m` more rows under V' (`[V'; V'_IAO]`, ld `n + m`), so the loop's
//! turn read brings it down with the LIVVOs and the step reads nothing
//! more. Knizia's bond reading of them is `fb-steps`' record's.

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, blas_extent, part, part_mut};
use fb_localization_sys::FB_PM_MAX_OCCUPIED;
use fb_recipes::congruence;

use crate::iao::Minimal;
use crate::{Block, BlockInfo, BlockSpans, GPU0, LEFT, OP_N, OP_T, block_layout, localize_over};

/// The eigensolves: P's, then G's.
const SOLVES: usize = 2;

/// The angular momenta a LIVVO's populations split by: s, p, d and f,
/// MINAO's reach.
pub const MOMENTA: usize = 4;

/// Where [`localize_virtuals`] writes its four results.
///
/// The LIVVOs' host copy (`n × v`)
/// and their `⟨l|F|l⟩` (`v`), each canonical virtual's `t_val`
/// (`n − n_alpha`), and each LIVVO's populations by atom and l
/// (`MOMENTA n_atom v`, element `l + MOMENTA (A + n_atom j)`).
pub struct LivvoInto<'o> {
    /// The LIVVOs, `n × v`, ascending in `⟨l|F|l⟩`.
    pub c_host: &'o mut [f64],
    /// Their `⟨l|F|l⟩`, `v`.
    pub energies: &'o mut [f64],
    /// Each canonical virtual's squared projection on the LIVVOs' span.
    pub valence_character: &'o mut [f64],
    /// Each LIVVO's IAO population by atom and angular momentum.
    pub populations: &'o mut [f64],
}

/// Refuse the LIVVOs at `n` AOs, `n_alpha` occupied orbitals and
/// `n_atom` atoms over `minimal`: more than the kernels' count, a product
/// past the BLAS's i32, or a MINAO shell past f.
///
/// # Errors
/// `Unsupported` for each.
pub fn check_livvo(n: usize, n_alpha: usize, n_atom: usize, minimal: &Minimal) -> Status {
    let m = minimal.n();
    let v = m - n_alpha;
    let fits = |k: Option<usize>| k.is_some_and(|k| i32::try_from(k).is_ok());
    if v > FB_PM_MAX_OCCUPIED as usize
        || !fits(n.checked_mul(n))
        || !fits(n.checked_add(m).and_then(|r| r.checked_mul(v)))
        || !fits(v.checked_mul(v).and_then(|v2| v2.checked_mul(n_atom)))
    {
        return Err(Error::unsupported(format!(
            "[scf.localization] livvo = true: {v} valence virtual orbitals over {n} AOs and \
             {n_atom} atoms, past the kernels' {FB_PM_MAX_OCCUPIED} or the i32 the products take"
        )));
    }
    if let Some(shell) = (minimal.basis.shells().iter())
        .find(|s| usize::try_from(s.angular_momentum()).is_ok_and(|l| l >= MOMENTA))
    {
        return Err(Error::unsupported(format!(
            "[scf.localization] livvo = true: a MINAO shell at l = {}, past the f the \
             populations split by",
            shell.angular_momentum()
        )));
    }
    Ok(())
}

/// The LIVVOs' tenants at `n` AOs, `m` MINAO functions and `k` occupied
/// columns: the VVOs' products and eigensolves, then the sweeps' block at
/// width `v = m − k` over `n + m` rows.
pub struct LivvoSpans {
    /// P, then its eigenvectors, `m × m`.
    vectors: Span<f64>,
    values: Span<f64>,
    v: Span<f64>,
    sv: Span<f64>,
    y: Span<f64>,
    ye: Span<f64>,
    /// G, then W, `v × v`.
    g: Span<f64>,
    eps: Span<f64>,
    /// `[V'; V'_IAO]`, `(n + m) × v`.
    c: Span<f64>,
    /// `V'_IAO`, `m × v`.
    c_iao: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    h_info: Span<i32>,
    /// Y's pinned end, `(n − k) × v`.
    h_y: Span<f64>,
    /// The sweeps' sorted `[L; L_IAO]`, `(n + m) × v`.
    h_c: Span<f64>,
    block: BlockSpans,
}

/// The LIVVO layout (the module doc's), appended to `dev` and `pin`,
/// `lwork` the eigensolves' work at `m` and `v`.
pub fn livvo_layout(
    dev: &mut Layout,
    pin: &mut Layout,
    (n, m, k, n_atom): (usize, usize, usize, usize),
    lwork: usize,
) -> LivvoSpans {
    let (v, r) = (m - k, n - k);
    LivvoSpans {
        vectors: dev.span(m * m),
        values: dev.span(m),
        v: dev.span(n * v),
        sv: dev.span(n * v),
        y: dev.span(r * v),
        ye: dev.span(r * v),
        g: dev.span(v * v),
        eps: dev.span(v),
        c: dev.span((n + m) * v),
        c_iao: dev.span(m * v),
        work: dev.span(lwork),
        info: dev.span(SOLVES),
        h_info: pin.span(SOLVES),
        h_y: pin.span(r * v),
        h_c: pin.span((n + m) * v),
        block: block_layout(dev, pin, n + m, n_atom, v),
    }
}

/// The LIVVOs of `block`'s occupied columns into `into`.
///
/// The module doc's
/// VVOs from the `iao` and `c_iao` [`intrinsic_atomic_orbitals`](crate::iao::intrinsic_atomic_orbitals)
/// built over `minimal`, then their sweeps, on gpu0's guarded stream.
/// `block.c` and `block.epsilon` are the SCF's every column and energy,
/// `block.m` the occupied count `k`; nothing runs for no LIVVO, every
/// `t_val` then 0.
///
/// # Errors
/// An enqueue's or a copy's failure; `Numerical` for an eigensolve that
/// did not converge; the sweeps' `MaxIterationsExceeded`.
#[requires(le!(block.n * block.n, block.c.len()), "localize_virtuals: c holds every column")]
#[requires(le!(block.n, block.epsilon.len()), "localize_virtuals: epsilon holds every energy")]
#[requires(le!(block.m, minimal.n()), "localize_virtuals: MINAO spans the occupied columns")]
#[debug_requires(
    into.valence_character.len() + block.m == block.n,
    "localize_virtuals: a t_val for every virtual"
)]
pub fn localize_virtuals<S, I, D>(
    gpu: &GpuResources,
    basis: &BasisSet,
    scratch: &Lease<'_>,
    spans: LivvoSpans,
    (minimal, iao, c_iao): (&Minimal, &D, &D),
    block: &Block<'_, S, I>,
    into: LivvoInto<'_>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let (n, k, m) = (block.n, block.m, minimal.n());
    let (v, r) = (m - k, n - k);
    if v == 0 {
        into.valence_character.fill(0.0);
        return Ok(BlockInfo {
            before: 0.0,
            after: 0.0,
            sweeps: 0,
        });
    }
    let (ni, mi, ki) = (
        blas_extent("n", n)?,
        blas_extent("m", m)?,
        blas_extent("k", k)?,
    );
    let (vi, ri) = (blas_extent("v", v)?, blas_extent("r", r)?);
    let dims = Extents {
        n,
        k,
        m,
        v,
        r,
        ni,
        mi,
        ki,
        vi,
        ri,
    };
    let dev = |span| scratch.device(GPU0, span);
    let mut on = Virtuals {
        p: dev(spans.vectors),
        values: dev(spans.values),
        work: dev(spans.work),
        info: scratch.device(GPU0, spans.info),
        vvo: dev(spans.v),
        sv: dev(spans.sv),
        y: dev(spans.y),
        ye: dev(spans.ye),
        g: dev(spans.g),
        eps: dev(spans.eps),
        c: dev(spans.c),
        v_iao: dev(spans.c_iao),
    };
    valence_virtuals(gpu, dims, iao, c_iao, &mut on)?;
    fock_rotation(gpu, dims, block, &mut on)?;
    stacked(gpu, dims, &mut on)?;
    let (h_info, h_y) = (
        scratch.pinned(GPU0, spans.h_info),
        scratch.pinned(GPU0, spans.h_y),
    );
    valence_character(gpu, dims, &on, h_info, h_y, into.valence_character)?;

    let options = crate::Options {
        exponent: 4,
        ..*block.options
    };
    let rows = n + m;
    let mut h_c = scratch.pinned(GPU0, spans.h_c);
    let info = localize_over(
        gpu,
        basis,
        scratch,
        spans.block,
        &Block {
            options: &options,
            s: block.s,
            c: &on.c,
            epsilon: &on.eps,
            n: rows,
            m: v,
        },
        Some((&on.v_iao, &minimal.basis)),
        &mut h_c,
        Some(&mut into.energies[..]),
    )?;
    let n_atom = basis.natoms() as usize;
    sorted_populations(dims, n_atom, minimal, &h_c, into.c_host, into.populations);
    Ok(info)
}

/// The LIVVOs' extents: the AOs `n`, the occupied columns `k`, MINAO's
/// functions `m`, the valence virtuals `v = m − k` and the canonical ones
/// `r = n − k`, and each as the BLAS takes it.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    k: usize,
    m: usize,
    v: usize,
    r: usize,
    ni: i32,
    mi: i32,
    ki: i32,
    vi: i32,
    ri: i32,
}

/// The VVOs' device tenants, [`LivvoSpans`]' carved from the lease.
struct Virtuals<'l> {
    /// P, then its eigenvectors, `m × m`.
    p: DeviceScratch<'l, f64>,
    values: DeviceScratch<'l, f64>,
    work: DeviceScratch<'l, f64>,
    info: DeviceScratch<'l, i32>,
    /// The VVOs, `n × v`.
    vvo: DeviceScratch<'l, f64>,
    sv: DeviceScratch<'l, f64>,
    y: DeviceScratch<'l, f64>,
    ye: DeviceScratch<'l, f64>,
    /// G, then W, `v × v`.
    g: DeviceScratch<'l, f64>,
    eps: DeviceScratch<'l, f64>,
    /// `[V'; V'_IAO]`, `(n + m) × v`.
    c: DeviceScratch<'l, f64>,
    /// `V'_IAO`, `m × v`.
    v_iao: DeviceScratch<'l, f64>,
}

/// `P = C_IAO C_IAOᵀ` and its eigenvectors over it, `U_0` its first `v`,
/// and the VVOs `V = IAO U_0` into `on.vvo`.
fn valence_virtuals<D: DeviceSlice<f64>>(
    gpu: &GpuResources,
    dims: Extents,
    iao: &D,
    c_iao: &D,
    on: &mut Virtuals<'_>,
) -> Status {
    let Extents {
        m,
        v,
        ni,
        mi,
        ki,
        vi,
        ..
    } = dims;
    gpu.gemm(
        OP_N, OP_T, mi, mi, ki, 1.0, c_iao, mi, c_iao, mi, 0.0, &mut on.p, mi,
    )?;
    let flag = &mut part_mut(&mut on.info, 0, 1);
    gpu.syevd(m, &mut on.p, &mut on.values, &mut on.work, flag)?;
    let u0 = part(&on.p, 0, m * v);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        vi,
        mi,
        1.0,
        iao,
        ni,
        &u0,
        mi,
        0.0,
        &mut on.vvo,
        ni,
    )
}

/// `G = Yᵀ diag(ε_vir) Y`, `Y = C_virᵀ (S V)`, and its eigenvectors W over
/// it in `on.g`, their eigenvalues in `on.eps`.
fn fock_rotation<S, I>(
    gpu: &GpuResources,
    dims: Extents,
    block: &Block<'_, S, I>,
    on: &mut Virtuals<'_>,
) -> Status
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
{
    let Extents {
        n, k, v, r, vi, ri, ..
    } = dims;
    let c_vir = part(block.c, n * k, n * r);
    congruence(
        gpu,
        (r, n, n, v),
        (OP_T, &c_vir),
        block.s,
        (OP_N, &on.vvo),
        (1.0, 0.0),
        &mut on.sv,
        &mut on.y,
    )?;
    let eps_vir = part(block.epsilon, k, r);
    gpu.dgmm(LEFT, ri, vi, &on.y, ri, &eps_vir, &mut on.ye, ri)?;
    gpu.gemm(
        OP_T, OP_N, vi, vi, ri, 1.0, &on.y, ri, &on.ye, ri, 0.0, &mut on.g, vi,
    )?;
    gpu.syevd(
        v,
        &mut on.g,
        &mut on.eps,
        &mut on.work,
        &mut part_mut(&mut on.info, 1, 1),
    )
}

/// `[V'; V'_IAO] = [V; U_0] W` into `on.c` at leading dimension `n + m`,
/// and `V'_IAO = U_0 W` alone into `on.v_iao`, for the populations'
/// launches.
fn stacked(gpu: &GpuResources, dims: Extents, on: &mut Virtuals<'_>) -> Status {
    let Extents {
        n,
        m,
        v,
        ni,
        mi,
        vi,
        ..
    } = dims;
    let u0 = part(&on.p, 0, m * v);
    let (rows, ldc) = (n + m, ni + mi);
    gpu.gemm(
        OP_N, OP_N, ni, vi, vi, 1.0, &on.vvo, ni, &on.g, vi, 0.0, &mut on.c, ldc,
    )?;
    let mut low = part_mut(&mut on.c, n, rows * v - n);
    gpu.gemm(
        OP_N, OP_N, mi, vi, vi, 1.0, &u0, mi, &on.g, vi, 0.0, &mut low, ldc,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        vi,
        vi,
        1.0,
        &u0,
        mi,
        &on.g,
        vi,
        0.0,
        &mut on.v_iao,
        mi,
    )
}

/// The two eigensolves' flags, and each canonical virtual's `t_val` from
/// Y read beside them, into `t_val`.
///
/// # Errors
/// A copy's failure; `Numerical` for an eigensolve that did not converge.
fn valence_character(
    gpu: &GpuResources,
    dims: Extents,
    on: &Virtuals<'_>,
    h_info: PinnedScratch<'_, i32>,
    h_y: PinnedScratch<'_, f64>,
    t_val: &mut [f64],
) -> Status {
    let Extents { v, r, .. } = dims;
    let stream = gpu.stream();
    let (flags, h_y) = (
        stream.download(h_info, &on.info)?,
        stream.download(h_y, &on.y)?,
    );
    let (flags, h_y) = solver_flag!(flags.join(h_y)?)?;
    if let Some(flag) = flags.iter().find(|&&f| f != 0) {
        return Err(Error::numerical(format!(
            "localization: a VVO eigensolve's info = {flag}"
        )));
    }
    for (a, t) in t_val.iter_mut().enumerate() {
        *t = (0..v).map(|l| h_y[a + r * l].powi(2)).sum();
    }
    Ok(())
}

/// Each sorted column of `h_c`, `[L; L_IAO]`: its L into `c_host`, its
/// `L_IAO` into `populations` by atom and angular momentum, MINAO function
/// by function.
fn sorted_populations(
    dims: Extents,
    n_atom: usize,
    minimal: &Minimal,
    h_c: &[f64],
    c_host: &mut [f64],
    populations: &mut [f64],
) {
    let Extents { n, m, .. } = dims;
    populations.fill(0.0);
    for (j, column) in h_c.chunks_exact(n + m).enumerate() {
        c_host[n * j..n * (j + 1)].copy_from_slice(&column[..n]);
        for (a, atom) in (0u32..).take(n_atom).enumerate() {
            let first = minimal.basis.atom_shell_offset(atom);
            for shell in first..first + minimal.basis.atom_shell_count(atom) {
                // check_livvo refused an l past f.
                #[expect(clippy::cast_sign_loss, reason = "Shell::new refuses a negative l")]
                let l = minimal.basis.shells()[shell as usize].angular_momentum() as usize;
                let r0 = n + minimal.basis.ao_offset_sphe(shell) as usize;
                let q: f64 = column[r0..=(r0 + 2 * l)].iter().map(|x| x * x).sum();
                populations[l + MOMENTA * (a + n_atom * j)] += q;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::check_livvo;
    use crate::iao::Minimal;

    /// Water's MINAO beside cc-pVDZ, at `n_alpha` occupied orbitals.
    fn water(n_alpha: usize) -> fb_core::error_handling::Result<Minimal> {
        let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n", 0, 1)
            .unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&m)
            .unwrap();
        let stamp = fb_io::basis::resolve_basis("minao")?;
        Minimal::new(stamp, &m, &basis, n_alpha, "[scf.localization]")
    }

    /// More occupied orbitals than MINAO's functions are refused at
    /// placement, and a product past i32 at the LIVVOs' check; water's
    /// LIVVOs are not.
    #[test]
    fn what_the_livvos_cannot_hold_is_refused() {
        let minimal = water(5).unwrap();
        assert_eq!(minimal.n(), 7, "water's MINAO: O 1s 2s 2p, two H 1s");
        check_livvo(24, 5, 3, &minimal).unwrap();
        let past = check_livvo(1 << 16, 5, 3, &minimal).unwrap_err();
        assert_eq!(past.kind, ErrorKind::Unsupported);
        assert!(past.message.contains("livvo = true"), "{}", past.message);
        let crowded = water(8).err().expect("8 occupied past MINAO's 7");
        assert_eq!(crowded.kind, ErrorKind::Unsupported);
        assert!(
            crowded.message.contains("more than MINAO's"),
            "{}",
            crowded.message
        );
    }
}
