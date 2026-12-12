//! The localized intrinsic valence virtual orbitals of
//! `[scf.localization] livvo = true`, in either mode (Derricotte and
//! Evangelista, J. Chem. Theory Comput. 13, 5984 (2017)), the port of
//! `cpp-final:src/localization/livvo`: the part of the IAOs' span
//! ([`iao`](super::iao)) orthogonal to every occupied column, `v = m −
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
//! `Uᵀ diag(ε_v) U` ([`localize_over`](super::localize_over)), is then each LIVVO's `⟨l|F|l⟩`,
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
//! more. Knizia's bond reading of them ([`Livvo::populations`],
//! `record::bonds`) is the record's.

use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, HeapSlab, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_localization_sys::FB_PM_MAX_OCCUPIED;

use contracts::requires;

use fb_localization::iao::Minimal;
use fb_localization::{Block, BlockSpans, block_layout, localize_over};

use super::LocalizationOutput;
use crate::bus::Shared;
use crate::steps::{GPU0, LEFT, OP_N, OP_T};

/// The eigensolves: P's, then G's.
const SOLVES: usize = 2;

/// The angular momenta a LIVVO's populations split by: s, p, d and f,
/// MINAO's reach.
pub(crate) const MOMENTA: usize = 4;

/// The LIVVOs of `livvo = true` and what they say about the virtuals.
pub struct Livvo {
    pub(super) orbitals: LocalizationOutput,
    pub(super) valence_character: HeapSlab<f64>,
    pub(super) populations: HeapSlab<f64>,
}

impl Livvo {
    /// The LIVVOs as [`LocalizationOutput`] holds localized orbitals,
    /// `n_ao × v`, ascending in `⟨l|F|l⟩`.
    #[must_use]
    pub fn orbitals(&self) -> &LocalizationOutput {
        &self.orbitals
    }

    /// `t_val` of each of the SCF's canonical virtuals, in its order,
    /// `n_ao − n_alpha`: its squared projection on the LIVVOs' span.
    #[must_use]
    pub fn valence_character(&self) -> &[f64] {
        &self.valence_character
    }

    /// Each LIVVO's IAO population on each atom split by angular
    /// momentum, s, p, d, f: element `l + 4 (A + n_atom j)` is LIVVO `j`'s
    /// on atom `A` at `l`. Each LIVVO's sums to one.
    #[must_use]
    pub fn populations(&self) -> &[f64] {
        &self.populations
    }
}

/// The LIVVOs' tenants at `n` AOs, `m` MINAO functions and `k` occupied
/// columns: the VVOs' products and eigensolves, then the sweeps' block at
/// width `v = m − k` over `n + m` rows.
pub(crate) struct LivvoSpans {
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
pub(crate) fn livvo_layout(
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

/// The LIVVOs' `Output` over `minimal`, its host copies `n_ao × v` and
/// `v`, the valence characters `n_ao − n_alpha` and the populations
/// `4 n_atom v` from `budget`.
///
/// # Errors
/// `Unsupported` for more LIVVOs than the kernels' count, a product past
/// the BLAS's i32, or a MINAO shell past f.
pub(super) fn livvo_output(
    shared: &Shared,
    budget: &Budget<'_>,
    minimal: &Minimal,
) -> Result<Box<Livvo>> {
    let dims = &shared.dims;
    let (n, m) = (dims.n_ao, minimal.n());
    let v = m - dims.n_alpha;
    let fits = |k: Option<usize>| k.is_some_and(|k| i32::try_from(k).is_ok());
    if v > FB_PM_MAX_OCCUPIED as usize
        || !fits(n.checked_mul(n))
        || !fits(n.checked_add(m).and_then(|r| r.checked_mul(v)))
        || !fits(v.checked_mul(v).and_then(|v2| v2.checked_mul(dims.n_atom)))
    {
        return Err(Error::unsupported(format!(
            "[scf.localization] livvo = true: {v} valence virtual orbitals over {n} AOs and \
             {} atoms, past the kernels' {FB_PM_MAX_OCCUPIED} or the i32 the products take",
            dims.n_atom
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
    let orbitals = LocalizationOutput {
        c_host: budget.heap(n * v),
        energies: budget.heap(v),
        before: 0.0,
        after: 0.0,
        sweeps: 0,
        n_cols: v,
        minimal: None,
        livvo: None,
    };
    Ok(Box::new(Livvo {
        orbitals,
        valence_character: budget.heap(n - dims.n_alpha),
        populations: budget.heap(MOMENTA * dims.n_atom * v),
    }))
}

/// The LIVVOs of `block`'s occupied columns into `out`: the module doc's
/// VVOs from the `iao` and `c_iao` [`intrinsic_atomic_orbitals`](fb_localization::iao::intrinsic_atomic_orbitals)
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
    out.valence_character.len() + block.m == block.n,
    "localize_virtuals: a t_val for every virtual"
)]
pub(super) fn localize_virtuals<S, I, D>(
    gpu: &GpuResources,
    shared: &Shared,
    scratch: &Lease<'_>,
    spans: LivvoSpans,
    (minimal, iao, c_iao): (&Minimal, &D, &D),
    block: &Block<'_, S, I>,
    out: &mut Livvo,
) -> Status
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let (n, k, m) = (block.n, block.m, minimal.n());
    let (v, r) = (m - k, n - k);
    (out.orbitals.before, out.orbitals.after, out.orbitals.sweeps) = (0.0, 0.0, 0);
    if v == 0 {
        out.valence_character.fill(0.0);
        return Ok(());
    }
    // In range: livvo_output refused an n², an (n + m) v, a v² n_atom past i32.
    let (ni, mi, ki, vi, ri) = (n as i32, m as i32, k as i32, v as i32, r as i32);
    let dev = |span| scratch.device(GPU0, span);
    let (mut p, mut values, mut work) = (dev(spans.vectors), dev(spans.values), dev(spans.work));
    let mut info = scratch.device(GPU0, spans.info);

    // P = C_IAO C_IAOᵀ, and its eigenvectors over it: U_0 its first v.
    gpu.gemm(
        OP_N, OP_T, mi, mi, ki, 1.0, c_iao, mi, c_iao, mi, 0.0, &mut p, mi,
    )?;
    let flag = &mut part_mut(&mut info, 0, 1);
    gpu.syevd(m, &mut p, &mut values, &mut work, flag)?;
    let u0 = part(&p, 0, m * v);
    let mut vvo = dev(spans.v);
    gpu.gemm(
        OP_N, OP_N, ni, vi, mi, 1.0, iao, ni, &u0, mi, 0.0, &mut vvo, ni,
    )?;

    // G = Yᵀ diag(ε_vir) Y, Y = C_virᵀ (S V), and W over it.
    let (mut sv, mut y, mut ye) = (dev(spans.sv), dev(spans.y), dev(spans.ye));
    let (mut g, mut eps) = (dev(spans.g), dev(spans.eps));
    gpu.gemm(
        OP_N, OP_N, ni, vi, ni, 1.0, block.s, ni, &vvo, ni, 0.0, &mut sv, ni,
    )?;
    let c_vir = part(block.c, n * k, n * r);
    gpu.gemm(
        OP_T, OP_N, ri, vi, ni, 1.0, &c_vir, ni, &sv, ni, 0.0, &mut y, ri,
    )?;
    let eps_vir = part(block.epsilon, k, r);
    gpu.dgmm(LEFT, ri, vi, &y, ri, &eps_vir, &mut ye, ri)?;
    gpu.gemm(
        OP_T, OP_N, vi, vi, ri, 1.0, &y, ri, &ye, ri, 0.0, &mut g, vi,
    )?;
    gpu.syevd(
        v,
        &mut g,
        &mut eps,
        &mut work,
        &mut part_mut(&mut info, 1, 1),
    )?;

    // [V'; V'_IAO] = [V; U_0] W, ld n + m, and V'_IAO = U_0 W alone for
    // the populations' launches.
    let (mut c, mut v_iao) = (dev(spans.c), dev(spans.c_iao));
    let (rows, ldc) = (n + m, ni + mi);
    gpu.gemm(
        OP_N, OP_N, ni, vi, vi, 1.0, &vvo, ni, &g, vi, 0.0, &mut c, ldc,
    )?;
    let mut low = part_mut(&mut c, n, rows * v - n);
    gpu.gemm(
        OP_N, OP_N, mi, vi, vi, 1.0, &u0, mi, &g, vi, 0.0, &mut low, ldc,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, vi, vi, 1.0, &u0, mi, &g, vi, 0.0, &mut v_iao, mi,
    )?;
    // The flags, and Y beside them for t_val.
    let on = gpu.stream();
    let (flags, h_y) = (
        on.download(scratch.pinned(GPU0, spans.h_info), &info)?,
        on.download(scratch.pinned(GPU0, spans.h_y), &y)?,
    );
    let (flags, h_y) = solver_flag!(flags.join(h_y)?)?;
    if let Some(flag) = flags.iter().find(|&&f| f != 0) {
        return Err(Error::numerical(format!(
            "localization: a VVO eigensolve's info = {flag}"
        )));
    }
    for (a, t) in out.valence_character.iter_mut().enumerate() {
        *t = (0..v).map(|l| h_y[a + r * l].powi(2)).sum();
    }

    let options = fb_localization::Options {
        exponent: 4,
        ..*block.options
    };
    let mut h_c = scratch.pinned(GPU0, spans.h_c);
    let orbitals = &mut out.orbitals;
    let info = localize_over(
        gpu,
        &shared.basis,
        scratch,
        spans.block,
        &Block {
            options: &options,
            s: block.s,
            c: &c,
            epsilon: &eps,
            n: rows,
            m: v,
        },
        Some((&v_iao, &minimal.basis)),
        &mut h_c,
        Some(&mut orbitals.energies[..]),
    )?;
    // Each sorted column's L into the host copy, its L_IAO into the
    // populations, MINAO function by function.
    let n_atom = shared.dims.n_atom;
    out.populations.fill(0.0);
    for (j, column) in h_c.chunks_exact(rows).enumerate() {
        orbitals.c_host[n * j..n * (j + 1)].copy_from_slice(&column[..n]);
        for a in 0..n_atom {
            // In range: a < n_atom, a u32.
            let first = minimal.basis.atom_shell_offset(a as u32);
            for shell in first..first + minimal.basis.atom_shell_count(a as u32) {
                // In range: livvo_output refused an l past f.
                let l = minimal.basis.shells()[shell as usize].angular_momentum() as usize;
                let r0 = n + minimal.basis.ao_offset_sphe(shell) as usize;
                let q: f64 = column[r0..r0 + 2 * l + 1].iter().map(|x| x * x).sum();
                out.populations[l + MOMENTA * (a + n_atom * j)] += q;
            }
        }
    }
    (orbitals.before, orbitals.after, orbitals.sweeps) = (info.before, info.after, info.sweeps);
    Ok(())
}
