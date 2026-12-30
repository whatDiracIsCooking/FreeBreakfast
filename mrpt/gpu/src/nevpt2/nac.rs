//! Builds the QD-NEVPT2 PT2 transition density, SC and PC.
//!
//! It is the port of `cpp-final:src/nevpt2/nac/pt2_density.cpp`'s
//! `sc_pt2_transition_density` and `pc_pt2_transition_density`, the C++
//! nac README's "The PT2 transition density" the spec,
//! `docs/nevpt2_gradient.md`'s "The coupling" the design and
//! `docs/nevpt2/nevpt2.tex`'s "The PT2 transition density" the derivation.
//!
//! ```text
//! D^PT2_xy = Σ_MN T_MN ⟨Ψ_M⁽¹⁾|E_xy|N⟩
//! ```
//!
//! E_xy spin summed, Ψ_M⁽¹⁾ state M's first-order wave function, SC's or
//! PC's, and |N⟩ state N's reference, over all `n_mo` orbitals (core,
//! active, virtual) and every electron: there is no frozen core. It is the
//! one quantity d^PT2 adds to the CASSCF coupling, taken by
//! `fb_mcscf::nac`'s combination as its caller's density D^X.
//!
//! **Only antisymmetric T.** T is checked antisymmetric to 1e-12 of its
//! largest element and taken as `a = ½ (T − Tᵀ)`, so only transitions
//! M ≠ N enter, and every term that reads no RDM, whose factor is
//! ⟨M|N⟩ = 0, is dropped, as in the effective Hamiltonians' transition
//! entries.
//!
//! **Three blocks.** E_xy|N⟩ is in the first-order interacting space only
//! at (x, y) = (t, i), (a, t) and (a, i) (i core, t active, a virtual);
//! every other element of D is exactly zero. Each block is one class's,
//! Si's, Sr's and Sir's, where E_xy|N⟩ is the class's one-body function
//! χ_y^N and Ψ_M⁽¹⁾ a combination of its internal functions φ^M_μ and, for
//! SC, of χ^M. With the **T-weighted transition RDMs** `ρ^M = Σ_N a_MN
//! γ^(MN)` (dm1 and dm2, bra M) each block reads only
//! `⟨φ^M_μ|E_xy|ρ^M⟩ = S₁(ρ^M)[μ, y]`, the class's PC S₁ over ρ^M, and
//! `⟨χ^M_a|E_xy|ρ^M⟩ = S₁₁(ρ^M)[a, y]`: no dm3, no f3, no 4-RDM.
//!
//! | class | block | S₁(ρ) | S₁₁(ρ) |
//! |---|---|---|---|
//! | Sr, over r | D[r, u] | `ρ2[r′,p,q,u]` at μ = (p, q, r′) | `ρ1[a, u]` |
//! | Si, over i | D[u, i] | `dm2_h(ρ)[r,p,q,u]`, `dm2_h[a,b,c,d] = 2 ρ1[a,b] δ_cd − ρ2[a,b,d,c]` | `−ρ1[u, a]` |
//! | Sir, over (r, i) | D[r, i] | `[2 ρ1[q,p]; −ρ1[q,p]]` at μ = (x, p, q) | 0 |
//!
//! **SC.** Ψ_M⁽¹⁾ holds `c_t P_t V|M⟩` per perturber t, `P_t V|M⟩ =
//! Σ_μ x_tμ φ_μ + Σ_a h1_ta χ_a`, x_t the slab row, h1_t `h1e_v`'s and
//! `c_t` the ket's [`sc::ClassEnergy::amplitudes`]. So
//!
//! ```text
//! Sr:   D[r, u] = Σ_M c^M_r (Σ_pqs x[r,p,q,s] ρ2^M[s,p,q,u] + Σ_a h1e_v_sr[r,a] ρ1^M[a,u])
//! Si:   D[u, i] = Σ_M c^M_i (Σ_pqr x[q,p,i,r] dm2_h(ρ^M)[r,p,q,u] − Σ_a h1e_v_si[a,i] ρ1^M[u,a])
//! Sir:  D[r, i] = Σ_M c^M_ri Σ_pq (2 x1[r,p,i,q] − x2[r,p,q,i]) ρ1^M[q,p]
//! ```
//!
//! On gpu0 every state's bracket `W^M`, one walk of each class's slabs (Sr;
//! Si; Sir1 and Sir2) a [`Batch`] at a time, the energy's own subscripts
//! with ρ^M in place of the metric; on the host, as the energy's finish,
//! `Σ_M c^M ⊙ W^M` (`c` a row's for Sr and Si, an element's for Sir).
//!
//! **PC.** Ψ_M⁽¹⁾ holds `−Σ_k g_tk Σ_μ U_M[μ, k] φ_μ` per tuple t, U_M and
//! g_M state M's own walk's, so with `W^M = S₁(ρ^M)ᵀ U_M` the block's row t
//! is `−Σ_M Σ_k g^M_tk W^M[·, k]`. Each live state's Sr, Si and Sir walk
//! their own slabs again, as [`pc::class_energy`] does, and each amplitude
//! adds into its row as the walk's finish forms it: no state's amplitudes
//! are held past their batch. S₁(ρ^M) is built on gpu0 and read
//! back, and W^M formed on the host from it and the walk's U.
//!
//! **Uniform.** Under the uniform perturber space (`docs/nevpt2.md`, "The
//! uniform perturber space"; `pc`'s "The uniform solve") Ψ⁽¹⁾_M lies in
//! the union of every root's functions, the stacked basis `φ^M′_μ` over
//! the compound index (M′ μ), and one walk a class forms every root's
//! amplitudes in h's eigenframe, `h = V e Vᵀ`, `Ψ⁽¹⁾_M = Σ_k V_Mk Ψ′⁽¹⁾_k`.
//! So with `a′ = Vᵀ a` (`a′_kN = Σ_M V_Mk a_MN`) and the off-root
//! weighted RDMs `ρ^(k,M′) = Σ_N a′_kN γ^(M′N)`, bra M′,
//!
//! ```text
//! W^k = Σ_M′ S₁(ρ^(k,M′))ᵀ U_M′        D's row t −= Σ_k Σ_λ g′_k,tλ W^k[·, λ]
//! ```
//!
//! U_M′ the stacked U's rows of M′. Every S₁(ρ^(k,M′)) is built on gpu0
//! and read back before the walks, and W^k formed on the host from them
//! and the walk's U at the ket's first amplitude.
//!
//! D is assembled on the host from the three blocks and put up whole,
//! `n_mo × n_mo` column-major, D_xy at `x + n_mo y`: the layout
//! `fb_mcscf::nac` takes D^X in.
//!
//! # The interstate coupling h_PQ
//!
//! The coupling's numerator between QD states P and Q, bra P and ket Q
//! (`docs/nevpt2_gradient.md`, "The coupling"; `nevpt2.tex`, "The
//! derivative coupling"; the C++ gradient README's "The interstate
//! coupling h_PQ"), R H_eff's eigenvectors over the CASSCF roots:
//!
//! ```text
//! h_PQ = R_Pᵀ (∇H_eff) R_Q = G(W^PQ)      W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ),  tr W^PQ = 0
//! T^PQ = ½ (R_P R_Qᵀ − R_Q R_Pᵀ)
//! ```
//!
//! [`pair`] builds W^PQ and T^PQ on the host, with the gap and the
//! refusals. h_PQ's Lagrangian is the W form
//! ([`super::lagrangian::Tenants::qd_lagrangian`]) at W^PQ, the core off (ω = 0), its
//! Z-vector at [`Pair::tolerance`]. Its multipliers, its
//! extra adjoint (h̄, Λ, X) and ζ's pair coefficients are what the
//! derivative pass takes for h_PQ; d^NEV = h_PQ / (E_Q − E_P). T^PQ is
//! d^CAS's and D^PT2's (the next section). At P = Q W^PQ is the state's u_P u_Pᵀ bit
//! for bit (½ (x + x) = x), so a state's Lagrangian and a coupling's are
//! one code path. h_PQ carries R_P's sign times R_Q's, so a consumer
//! pairing it with T^PQ takes both from one [`Pair`]; W^PQ is symmetric in
//! P and Q element by element, so h_QP = h_PQ. This is the pair half of
//! `cpp-final:src/nevpt2/nac`.
//!
//! # d^CAS and d^PT2
//!
//! The coupling's two other functionals (`docs/nevpt2_gradient.md`, "The
//! coupling"), each `fb_mcscf::nac`'s combination of couplings
//! ([`fb_mcscf::nac::Tenants::combination`]) with its own Z-vector:
//!
//! ```text
//! d^CAS = Σ_MN T^PQ_MN ⟨M|∇N⟩                   the combination at T^PQ
//! d^PT2 = Σ_xy D^PT2_xy ⟨φ_x|∇φ_y⟩               the combination at T = 0, D^X = D^PT2
//! ```
//!
//! Both are solved at `fb_mcscf::nac::tolerance` of [`Pair::root_gap`],
//! D^PT2 the caller's at T^PQ, [`sc_pt2_transition_density`] over a
//! diagonal QD call's kets, [`pc_pt2_transition_density`] over its own
//! walks or [`uniform_pt2_transition_density`] over the uniform ones. Each hands back its multipliers (Z, z, Θ), its residual and its
//! basis-motion matrix; d^PT2's
//! right-hand side is D^PT2's orbital response alone, with no CI and no
//! rotation rows, and its pair coefficients are zero. T^PQ carries R_P's
//! sign times R_Q's, as h_PQ does: both come from one [`Pair`].
//!
//! # The summed functional
//!
//! With `[nac] pieces = false` the three functionals are one derivative
//! pass: h_PQ's plus (E_Q − E_P) times d^CAS's and d^PT2's, which the pass
//! is linear in. So are the Z-vector, Θ and u in their right-hand side, and
//! the basis motion in T and D^X: d^CAS's and d^PT2's sum is one
//! combination, at T^PQ with D^X = D^PT2, and its right-hand side
//! (`fb_mcscf::nac::Tenants::combination_rhs`) joins h_PQ's at that scale,
//! one solve in place of two (the fold, the QD Lagrangian's `extra`):
//! only its pair coefficients P are left to join ζ's pair matrix.
//! [`sum_pieces`] is the same sum over the two solves apart, which the fold
//! equals by linearity, and [`coupling`]'s one pass is the summed
//! numerator.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{put, read};
use super::lagrangian::state;
use super::pc;
use super::qd::states;
use super::sc::{self, EnergyInputs, Plan, fit, slab_dims};
use crate::class::{self, Batch, Class};
use crate::integrals::{BlockSource, Counts, slab};
use crate::intermediates::{einsum, einsum_scratch};

/// Two CASSCF roots T^PQ couples are refused under this gap, hartree:
/// `fb_mcscf::nac`'s.
const ROOT_GAP_FLOOR: f64 = 1e-8;

/// How far T may be from antisymmetric, of its largest element: the C++'s
/// `kPt2AntisymmetryTol`, and `fb_mcscf::nac`'s.
const ANTISYMMETRY: f64 = 1e-12;

/// The three classes with a block of D, in the module's table's order.
const CLASSES: [Class; 3] = [Class::Sr, Class::Si, Class::Sir];

/// Sr's and Si's S₁ over their two-index RDM, `S₁[(p, q, r), a]`.
const S1: &str = "rpqa->pqra";

/// A class's block of D: its rows, the batch axis, and its columns.
fn block(class: Class, c: &Counts) -> (usize, usize) {
    match class {
        Class::Sr => (c.virt, c.act),
        Class::Si => (c.core, c.act),
        _ => (c.virt, c.core),
    }
}

/// A class's place in [`Class::ALL`], where a ket's classes are.
fn slot(class: Class) -> usize {
    Class::ALL.iter().position(|&k| k == class).unwrap_or(0)
}

/// `a = ½ (T − Tᵀ)`, row-major (`a[M n + N]` the weight of γ^(MN)), from
/// `t`, T column-major `n × n` (T_MN at `M + n N`) as `fb_mcscf::nac`
/// takes it; `InvalidConfig` naming `who` for a T not `n × n`, not finite
/// or not antisymmetric to [`ANTISYMMETRY`] of its largest element.
fn weights(who: &str, t: &[f64], n: usize) -> Result<Vec<f64>> {
    if t.len() != n * n || t.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "{who}: T is {} finite numbers, a matrix over the {n} states",
            t.len()
        )));
    }
    let largest = t.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    for m in 0..n {
        for k in m..n {
            let (upper, lower) = (t[m + n * k], t[k + n * m]);
            if (upper + lower).abs() > ANTISYMMETRY * largest {
                return Err(Error::config(format!(
                    "{who}: T is not antisymmetric: T_{m}{k} = {upper:e} and T_{k}{m} = \
                     {lower:e}, beyond {ANTISYMMETRY:.0e} of its largest {largest:e}"
                )));
            }
        }
    }
    Ok((0..n * n)
        .map(|at| {
            let (m, k) = (at / n, at % n);
            if m == k {
                0.0
            } else {
                0.5 * (t[m + n * k] - t[k + n * m])
            }
        })
        .collect())
}

/// What both densities check before anything is enqueued: n, the
/// weights, which states are live (some `a_MN ≠ 0`), and the first given
/// entry, whose `h1e_v_*` and δ every entry shares. `InvalidConfig` naming
/// `who` for [`states`]' refusals, T's, `kets` not n, or a pair a
/// weight reads omitted.
fn check<'p, 'a>(
    who: &str,
    pairs: &'p [Option<EnergyInputs<'a>>],
    kets: usize,
    t: &[f64],
) -> Result<(usize, Vec<f64>, Vec<bool>, &'p EnergyInputs<'a>)> {
    let n = states(who, pairs)?;
    let a = weights(who, t, n)?;
    if kets != n {
        return Err(Error::config(format!(
            "{who}: {kets} kets are given for {n} states"
        )));
    }
    for (at, &w) in a.iter().enumerate() {
        if w != 0.0 && pairs[at].is_none() {
            return Err(Error::config(format!(
                "{who}: T weighs pair ({}, {}), which is omitted",
                at / n,
                at % n
            )));
        }
    }
    let live = (0..n)
        .map(|m| a[m * n..(m + 1) * n].iter().any(|&w| w != 0.0))
        .collect();
    let first = pairs
        .iter()
        .flatten()
        .next()
        .ok_or_else(|| Error::config(format!("{who}: every entry is omitted")))?;
    Ok((n, a, live, first))
}

/// The doubles of one state's ρ: dm1, dm2 and dm2_h.
fn rho_len(n: usize) -> usize {
    n * n + 2 * n.pow(4)
}

/// The scratch ρ's build takes beside it: dm2_h's two rows.
fn rho_work(n: usize) -> Result<usize> {
    let (two, four) = ([n; 2], [n; 4]);
    Ok(
        einsum_scratch("ab,cd->abcd", &[&two, &two], &four)?.max(einsum_scratch(
            "abcd->abdc",
            &[&four],
            &four,
        )?),
    )
}

/// A ρ into `rho`, [`rho_len`] doubles, over the weights `a` and the
/// entries `row` of one bra (state M's: `a_MN` and `pairs[M n + N]`):
/// `ρ1 = Σ_N a_N dm1^(N)`, `ρ2` likewise of dm2, then `dm2_h(ρ)` over δ
/// `delta`. `work` holds [`rho_work`]'s. Enqueue-only.
#[track_caller]
fn rho(
    gpu: &GpuResources,
    n: usize,
    (a, row): (&[f64], &[Option<EnergyInputs<'_>>]),
    delta: Part<'_, f64>,
    rho: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (two, four) = ([n; 2], [n; 4]);
    let (mut r1, mut rest) = split_at_mut(rho, n * n);
    let (mut r2, mut h) = split_at_mut(&mut rest, n.pow(4));
    gpu.stream().zero(&mut r1)?;
    gpu.stream().zero(&mut r2)?;
    gpu.stream().zero(&mut h)?;
    let (b2, b4) = (Block::whole(&two), Block::whole(&four));
    for (&w, entry) in a.iter().zip(row) {
        let Some(pair) = entry.as_ref().filter(|_| w != 0.0) else {
            continue;
        };
        permute(gpu, w, (&pair.dm1, &b2), 1.0, (&mut r1, &b2))?;
        permute(gpu, w, (&pair.dm2, &b4), 1.0, (&mut r2, &b4))?;
    }
    let (r1, r2) = (part(&r1, 0, n * n), part(&r2, 0, n.pow(4)));
    let ops = [(r1, &two[..]), (delta, &two[..])];
    einsum(gpu, "ab,cd->abcd", &ops, None, 2.0, (&mut h, &four), work)?;
    einsum(
        gpu,
        "abcd->abdc",
        &[(r2, &four[..])],
        None,
        -1.0,
        (&mut h, &four),
        work,
    )
}

/// ρ's three parts in `rho` from `at` on.
fn parts(rho: &impl DeviceSlice<f64>, at: usize, n: usize) -> [Part<'_, f64>; 3] {
    let n4 = n.pow(4);
    [
        part(rho, at, n * n),
        part(rho, at + n * n, n4),
        part(rho, at + n * n + n4, n4),
    ]
}

/// The three blocks of D, each row-major as [`block`] gives it, on the
/// host.
struct Blocks([Vec<f64>; 3]);

impl Blocks {
    fn new(c: &Counts) -> Self {
        Self(CLASSES.map(|class| {
            let (rows, cols) = block(class, c);
            std::iter::repeat_n(0.0, rows * cols).collect()
        }))
    }

    /// D, `n_mo × n_mo` column-major, put up into `out` through the host
    /// end.
    #[track_caller]
    fn assemble<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        c: &Counts,
        host: &mut Option<H>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (nc, n, nv) = (c.core, c.act, c.virt);
        let nmo = nc + n + nv;
        let [sr, si, sir] = &self.0;
        let at = |x: usize, y: usize| -> f64 {
            // (a, t), (t, i), (a, i); zero elsewhere.
            if x >= nc + n && (nc..nc + n).contains(&y) {
                sr[(x - nc - n) * n + (y - nc)]
            } else if (nc..nc + n).contains(&x) && y < nc {
                si[y * n + (x - nc)]
            } else if x >= nc + n && y < nc {
                sir[(x - nc - n) * nc + y]
            } else {
                0.0
            }
        };
        let values = (0..nmo * nmo).map(|k| at(k % nmo, k / nmo));
        put(gpu, host, out, values)
    }
}

/// An SC class's walk at a batch of `width` over `ns` states: every
/// state's W, then its slabs and the larger of their build's scratch and
/// the contractions'; pinned, every state's W.
fn sc_plan(class: Class, counts: &Counts, ns: usize, width: usize) -> Result<Plan> {
    let (rows, cols) = block(class, counts);
    let n = counts.act;
    let step = (if width == 0 { rows } else { width.min(rows) }).max(1);
    let w = ns * rows * cols;
    let mut work = 0;
    let mut slabs = 0;
    for (k, &b) in sc::slabs(class).iter().enumerate() {
        let dims = slab_dims(b, counts, step);
        slabs += dims.iter().product::<usize>();
        work = work.max(b.scratch(counts, step));
        let (spec, rdm) = sc_term(class, k);
        let rdm_dims = [n; 4];
        work = work.max(einsum_scratch(
            spec,
            &[&dims, &rdm_dims[..rdm]],
            &[step, cols],
        )?);
    }
    if let Some((spec, h1e_dims, rdm_dims)) = sc_one_body(class, counts) {
        work = work.max(einsum_scratch(
            spec,
            &[&h1e_dims, &rdm_dims],
            &[rows, cols],
        )?);
    }
    Ok(Plan {
        step,
        device: w + slabs + work,
        pinned: w,
    })
}

/// The string contracting an SC class's slab `k` with ρ into W, and the
/// rank of the RDM it reads (ρ2 or dm2_h, else ρ1).
fn sc_term(class: Class, k: usize) -> (&'static str, usize) {
    match (class, k) {
        (Class::Sr, _) => ("ipqr,rpqa->ia", 4),
        (Class::Si, _) => ("qpir,rpqa->ia", 4),
        (_, 0) => ("rpiq,qp->ri", 2),
        _ => ("rpqi,qp->ri", 2),
    }
}

/// An SC class's one-body term over its whole `h1e_v`: the string, its
/// extents and ρ1's; Sir has none.
fn sc_one_body(class: Class, c: &Counts) -> Option<(&'static str, [usize; 2], [usize; 2])> {
    let n = c.act;
    match class {
        Class::Sr => Some(("ip,pa->ia", [c.virt, n], [n, n])),
        Class::Si => Some(("ai,ua->iu", [n, c.core], [n, n])),
        _ => None,
    }
}

/// Whether a class has a block over these counts.
fn has(class: Class, c: &Counts) -> bool {
    let (rows, cols) = block(class, c);
    rows * cols > 0 && c.act > 0
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_pt2_transition_density`] takes over `counts` for `states` states
/// at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one. They are every state's ρ
/// (dm1, dm2 and dm2_h, `n_act² + 2 n_act⁴`), then the larger of their
/// build's scratch and the largest class's walk (every state's W of its
/// block, its slabs at the batch and their contractions'); pinned, the
/// larger of every state's W of a block and D, `n_mo²`. Beside it the
/// kets' own walks, the effective Hamiltonian's, are the caller's.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::nac::sc_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, pinned) = sc_scratch(&counts, 2, Batch::Width(0)).unwrap();
/// let (one, _) = sc_scratch(&counts, 2, Batch::Width(1)).unwrap();
/// assert!(one <= whole);
/// assert_eq!(sc_scratch(&counts, 2, Batch::Budget).unwrap().0, one);
/// assert!(pinned >= 9 * 9);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn sc_scratch(counts: &Counts, states: usize, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    let n = counts.act;
    let nmo = counts.core + n + counts.virt;
    let mut device = rho_work(n)?;
    let mut pinned = nmo * nmo;
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let plan = sc_plan(class, counts, states, width)?;
        device = device.max(plan.device);
        pinned = pinned.max(plan.pinned);
    }
    Ok((states * rho_len(n) + device, pinned))
}

/// Writes the transition density D^PT2 at T `t` over SC's first-order wave
/// functions (the module's "SC") into `out` on gpu0.
///
/// `out` is `n_mo × n_mo` column-major (D_xy at `x + n_mo y`, core,
/// active, virtual). `pairs` are n × n entries row-major as
/// [`super::qd::sc_effective_hamiltonian`] takes them, `pairs[M n + N]`
/// bra M and ket N, every entry sharing the first given one's `h1e_v_*`
/// and δ; of each pair only dm1 and dm2 are read, and only where `½ (T_MN
/// − T_NM) ≠ 0`. `kets` are the n states' own amplitudes, `n · P`, as a
/// diagonal call of
/// [`super::qd::sc_effective_hamiltonian_with_denominator_into`] lays them
/// at its span's head (P every class's [`sc::perturbers`], a state's after
/// another's, its classes in [`Class::ALL`]'s order), whose Sr, Si and Sir
/// are Ψ_M⁽¹⁾'s. `t` is T, `n × n` column-major (T_MN at `M + n N`),
/// antisymmetric. Each class walks its slabs `batch` at a time over the MO
/// blocks `blocks`; `scratch` and `host` hold [`sc_scratch`]'s doubles. It
/// synchronizes once a read.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::sc_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ).
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     kets: &[f64],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     sc_pt2_transition_density(
///         gpu, counts, blocks, &pairs, kets, &t, Batch::Budget, host, scratch, d,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for pairs not n × n for
/// any n ≥ 1 or not sharing the first given entry's integrals, `kets` not
/// the n states' perturbers, T not `n × n`, not finite or not
/// antisymmetric within 1e-12 of its largest element, a pair T weighs
/// omitted, or `scratch` or `host`
/// under [`sc_scratch`]'s; a slab's, a contraction's or a copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n
            && p.dm2.len() == n.pow(4)
            && p.delta.len() == n * n
            && p.h1e_v_sr.len() == counts.virt * n
            && p.h1e_v_si.len() == n * counts.core
    }),
    "every given entry's dm1 and δ are n_act², its dm2 n_act⁴ and its h1e_v_sr and h1e_v_si \
     n_virt n_act and n_act n_core"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the blocks, the pairs and kets, T, the batch, the two tenants and the result"
)]
#[track_caller]
pub fn sc_pt2_transition_density<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[f64],
    t: &[f64],
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let who = "nevpt2::sc_pt2_transition_density";
    let per = Class::ALL.map(|c| sc::perturbers(c, counts));
    let total: usize = per.iter().sum();
    let (ns, a, live, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    if kets.len() != ns * total {
        return Err(Error::config(format!(
            "{who}: the kets are {} doubles, and the {ns} states' {total} perturbers each",
            kets.len()
        )));
    }
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let (rows, cols) = block(class, counts);
        let want = if class == Class::Sir {
            rows * cols
        } else {
            rows
        };
        if per[slot(class)] != want {
            return Err(Error::config(format!(
                "{who}: {class:?} has {} perturbers, and its block of D {want} rows",
                per[slot(class)]
            )));
        }
    }
    // A state's class `k` in `kets`.
    let ket = |m: usize, k: usize| {
        let at = m * total + per[..k].iter().sum::<usize>();
        &kets[at..at + per[k]]
    };
    let n = counts.act;
    let host_len = host.as_ref().map_or(0, H::len);
    let rhos = ns * rho_len(n);
    let (need, pinned) = sc_scratch(counts, ns, batch)?;
    if scratch.len() < rhos + rho_work(n)? || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes",
            scratch.len()
        )));
    }
    let (mut held, mut region) = split_at_mut(scratch, rhos);
    for m in (0..ns).filter(|&m| live[m]) {
        let mut one = part_mut(&mut held, m * rho_len(n), rho_len(n));
        let of = m * ns..(m + 1) * ns;
        rho(
            gpu,
            n,
            (&a[of.clone()], &pairs[of]),
            first.delta,
            &mut one,
            &mut region,
        )?;
    }
    let held = part(&held, 0, rhos);
    let mut d = Blocks::new(counts);
    for (b, class) in CLASSES.into_iter().enumerate() {
        if !has(class, counts) {
            continue;
        }
        let room = (region.len(), host_len);
        let width = match batch {
            Batch::Width(w) => w,
            Batch::Budget => fit(class, counts, room, |w| sc_plan(class, counts, ns, w))?,
        };
        let plan = sc_plan(class, counts, ns, width)?;
        if room.0 < plan.device {
            return Err(Error::config(format!(
                "{who}: {class:?}'s walk takes {} doubles of scratch beside ρ, and {} are left",
                plan.device, room.0
            )));
        }
        let rho_of = |m: usize| parts(&held, m * rho_len(n), n);
        sc_walk(
            gpu,
            class,
            counts,
            blocks,
            first,
            (ns, &live),
            &rho_of,
            plan.step,
            &mut region,
        )?;
        let (rows, cols) = block(class, counts);
        let len = rows * cols;
        let acc = &mut d.0[b];
        let w = read(gpu, host, &part(&region, 0, ns * len))?;
        // Σ_M c^M ⊙ W^M: c a row's for Sr and Si, an element's for Sir.
        for m in (0..ns).filter(|&m| live[m]) {
            let c = ket(m, slot(class));
            let wm = &w[m * len..(m + 1) * len];
            for (k, (to, &x)) in acc.iter_mut().zip(wm).enumerate() {
                let at = if class == Class::Sir { k } else { k / cols };
                *to += c[at] * x;
            }
        }
    }
    d.assemble(gpu, counts, host, out)
}

/// `n_mo`.
fn n_mo(c: &Counts) -> usize {
    c.core + c.act + c.virt
}

/// An SC class's every live state's W into the head of `region`, `ns`
/// blocks: the one-body term over the whole `h1e_v`, then the class's
/// slabs `step` rows at a time against ρ. Enqueue-only.
#[expect(
    clippy::too_many_arguments,
    reason = "the class, its blocks, the shared entry, the states and the region"
)]
#[track_caller]
fn sc_walk<'s>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    first: &EnergyInputs<'_>,
    (ns, live): (usize, &[bool]),
    rho_of: &impl Fn(usize) -> [Part<'s, f64>; 3],
    step: usize,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = counts.act;
    let (rows, cols) = block(class, counts);
    let len = rows * cols;
    let (mut w, mut rest) = split_at_mut(region, ns * len);
    gpu.stream().zero(&mut w)?;
    let lens: Vec<usize> = sc::slabs(class)
        .iter()
        .map(|&b| slab_dims(b, counts, step).iter().product())
        .collect();
    let (mut x, mut rest) = split_at_mut(&mut rest, lens[0]);
    let (mut y, mut work) = split_at_mut(&mut rest, lens.get(1).copied().unwrap_or(0));
    if let Some((spec, h1e_dims, rdm_dims)) = sc_one_body(class, counts) {
        let (h1e, alpha) = if class == Class::Sr {
            (first.h1e_v_sr, 1.0)
        } else {
            (first.h1e_v_si, -1.0)
        };
        for m in (0..ns).filter(|&m| live[m]) {
            let ops = [(h1e, &h1e_dims[..]), (rho_of(m)[0], &rdm_dims[..])];
            let mut to = part_mut(&mut w, m * len, len);
            einsum(
                gpu,
                spec,
                &ops,
                None,
                alpha,
                (&mut to, &[rows, cols]),
                &mut work,
            )?;
        }
    }
    let four = [n; 4];
    let mut b0 = 0;
    while b0 < rows {
        let b1 = (b0 + step).min(rows);
        let nb = b1 - b0;
        let dims: Vec<[usize; 4]> = sc::slabs(class)
            .iter()
            .map(|&b| slab_dims(b, counts, nb))
            .collect();
        for (k, (&b, buf)) in sc::slabs(class).iter().zip([&mut x, &mut y]).enumerate() {
            let mut to = part_mut(buf, 0, dims[k].iter().product());
            slab(gpu, counts, blocks, b, b0..b1, &mut to, &mut work)?;
        }
        let built = [
            part(&x, 0, dims[0].iter().product()),
            part(&y, 0, dims.get(1).map_or(0, |d| d.iter().product())),
        ];
        for m in (0..ns).filter(|&m| live[m]) {
            let [r1, r2, h] = rho_of(m);
            let mut to = part_mut(&mut w, m * len + b0 * cols, nb * cols);
            for (k, slab_dims) in dims.iter().enumerate() {
                let (spec, rank) = sc_term(class, k);
                let rdm = match (class, rank) {
                    (Class::Si, _) => (h, &four[..]),
                    (_, 4) => (r2, &four[..]),
                    _ => (r1, &four[..2]),
                };
                let alpha = match (class, k) {
                    (Class::Sir, 0) => 2.0,
                    (Class::Sir, _) => -1.0,
                    _ => 1.0,
                };
                let ops = [(built[k], &slab_dims[..]), rdm];
                einsum(
                    gpu,
                    spec,
                    &ops,
                    None,
                    alpha,
                    (&mut to, &[nb, cols]),
                    &mut work,
                )?;
            }
        }
        b0 = b1;
    }
    Ok(())
}

/// A PC class's basis size `d`, its S₁'s columns and its tuples, from
/// `pc`'s tables.
fn pc_shape(class: Class, c: &Counts) -> (usize, usize, usize) {
    let (d, extent) = class::sizes(class, c);
    let (rows, cols) = block(class, c);
    let tuples = if class == Class::Sir {
        rows * cols
    } else {
        extent
    };
    (d, class::n1(class, c.act), tuples)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_pt2_transition_density`] takes over `counts` beside its walks.
///
/// They are one state's ρ (dm1, dm2 and dm2_h, `n_act² + 2 n_act⁴`), then
/// the larger of its build's scratch and a class's S₁ and its einsum's;
/// pinned, the larger of D (`n_mo²`) and S₁. The states are taken one at a
/// time, and ρ and S₁ are done with before a state's walks, which take the
/// one scratch in turn: theirs, [`pc::scratch`]'s at the walk's batch, are
/// the caller's beside it.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::nac::pc_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, pinned) = pc_scratch(&counts).unwrap();
/// // Sr's S₁ is n_act³ × n_act, beside ρ.
/// assert!(device >= 9 + 2 * 81 + 27 * 3 && pinned >= 9 * 9);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn pc_scratch(counts: &Counts) -> Result<(usize, usize)> {
    let n = counts.act;
    let mut device = rho_work(n)?;
    let mut pinned = n_mo(counts).pow(2);
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let (d, n1, _) = pc_shape(class, counts);
        device = device.max(s1_len(class, counts)?);
        pinned = pinned.max(d * n1);
    }
    Ok((rho_len(n) + device, pinned))
}

/// The scratch a PC class's S₁ over ρ takes: S₁, `d × n1`, and its
/// einsum's.
fn s1_len(class: Class, c: &Counts) -> Result<usize> {
    let (d, n1, _) = pc_shape(class, c);
    let four = [c.act; 4];
    let work = if class == Class::Sir {
        0
    } else {
        einsum_scratch(S1, &[&four], &four)?
    };
    Ok(d * n1 + work)
}

/// Writes the transition density D^PT2 at T `t` over PC's first-order wave
/// functions (the module's "PC") into `out`, as
/// [`sc_pt2_transition_density`] writes it.
///
/// `pairs` and `t` are as it takes them, every live state's own entry
/// given: each live state M's Sr, Si and Sir walk their slabs `batch` at a
/// time over the MO blocks `blocks` on gpu0 ([`pc::class_energy`] of its
/// own entry at `floor`), and each amplitude `g^M_tk` adds into its
/// block's row t as the walk forms it, `−g^M_tk W^M[·, k]` with W^M =
/// S₁(ρ^M)ᵀ U_M formed on the host from S₁ read back and the walk's U, so
/// no amplitude is held past its batch. `scratch` and `host` hold
/// [`pc_scratch`]'s doubles and the walks' (the more of the two and of
/// [`pc::scratch`]'s for Sr, Si and Sir at `batch`, as
/// [`pc::class_energies_scratch`]'s are), `info` and `host_info` one `i32`
/// each.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::pc_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ).
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     pc_pt2_transition_density(
///         gpu, counts, blocks, &pairs, &t, Batch::Budget, 0.0, host, host_info, scratch, info,
///         d,
///     )
/// }
/// ```
///
/// # Errors
/// [`sc_pt2_transition_density`]'s `InvalidConfig` for the pairs and T,
/// before anything is enqueued, or a live state's own entry omitted, or
/// `scratch` or `host` under [`pc_scratch`]'s; [`pc::class_energy`]'s,
/// among them a walk's scratch under its own,
/// with the state in its context; a contraction's or a copy's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n && p.dm2.len() == n.pow(4) && p.delta.len() == n * n
    }),
    "every given entry's dm1 and δ are n_act² and its dm2 n_act⁴"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "the blocks, the pairs, T, the batch and floor, the four tenants and the result"
)]
#[track_caller]
pub fn pc_pt2_transition_density<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = (host, host_info, scratch, info);
    pc_density(
        gpu, counts, blocks, pairs, t, batch, floor, None, tenants, out,
    )
}

/// [`pc_pt2_transition_density`] with each class's U read into `span`, at
/// least [`pc_effective_hamiltonian_host`](super::qd::pc_effective_hamiltonian_host)'s
/// doubles, while the class walks, not onto the heap.
///
/// # Errors
/// [`pc_pt2_transition_density`]'s, and `InvalidConfig`, before anything
/// is enqueued, for a `span` under its doubles.
///
/// # Panics
/// [`pc_pt2_transition_density`]'s.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n && p.dm2.len() == n.pow(4) && p.delta.len() == n * n
    }),
    "every given entry's dm1 and δ are n_act² and its dm2 n_act⁴"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc_pt2_transition_density's and the span"
)]
#[track_caller]
pub fn pc_pt2_transition_density_into<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    floor: f64,
    span: &mut [f64],
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = (host, host_info, scratch, info);
    pc_density(
        gpu,
        counts,
        blocks,
        pairs,
        t,
        batch,
        floor,
        Some(span),
        tenants,
        out,
    )
}

/// [`pc_pt2_transition_density`]'s body, each class's U in `span` when it
/// is given ([`pc_pt2_transition_density_into`]).
#[expect(
    clippy::too_many_arguments,
    reason = "pc_pt2_transition_density's, the span and its tenants"
)]
#[track_caller]
fn pc_density<H, I, S, F>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    floor: f64,
    mut span: Option<&mut [f64]>,
    (host, host_info, scratch, info): (&mut Option<H>, &mut Option<I>, &mut S, &mut F),
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    F: DeviceSliceMut<i32>,
{
    let who = "nevpt2::pc_pt2_transition_density";
    let (ns, a, live, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    let n = counts.act;
    if let Some(m) = (0..ns).find(|&m| live[m] && pairs[m * ns + m].is_none()) {
        return Err(Error::config(format!(
            "{who}: state {m}'s own entry is omitted, and T weighs it"
        )));
    }
    let wanted = super::qd::pc_effective_hamiltonian_host(counts);
    if let Some(span) = span.as_ref().filter(|s| s.len() < wanted) {
        return Err(Error::config(format!(
            "{who}: its span is {} doubles, under the {wanted} a class's U takes",
            span.len()
        )));
    }
    let (need, pinned) = pc_scratch(counts)?;
    let host_len = host.as_ref().map_or(0, H::len);
    if scratch.len() < need || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes beside its walks",
            scratch.len()
        )));
    }
    let mut d = Blocks::new(counts);
    for m in (0..ns).filter(|&m| live[m]) {
        let Some(own) = &pairs[m * ns + m] else {
            continue;
        };
        // ρ^M and each class's S₁ over it, read back before the walks
        // take the scratch.
        let mut s1s = Vec::new();
        {
            let (mut one, mut region) = split_at_mut(scratch, rho_len(n));
            let of = m * ns..(m + 1) * ns;
            rho(
                gpu,
                n,
                (&a[of.clone()], &pairs[of]),
                first.delta,
                &mut one,
                &mut region,
            )?;
            let rho_m = parts(&one, 0, n);
            for class in CLASSES {
                if has(class, counts) {
                    let (dd, n1, _) = pc_shape(class, counts);
                    s1_of(gpu, class, counts, rho_m, &mut region)?;
                    s1s.push(read(gpu, host, &part(&region, 0, dd * n1))?);
                } else {
                    s1s.push(Vec::new());
                }
            }
        }
        for (b, (class, s1)) in CLASSES.into_iter().zip(&s1s).enumerate() {
            if !has(class, counts) {
                continue;
            }
            let (dd, n1, _) = pc_shape(class, counts);
            let acc = &mut d.0[b];
            // W = S₁ᵀ U, row-major n1 × m, formed at the walk's first
            // amplitude, U column-major d × m.
            let mut w: Vec<f64> = Vec::new();
            let mut each = |u: &[f64], t: usize, k: usize, g: f64| {
                let kept = u.len() / dd;
                if w.is_empty() {
                    w = (0..n1 * kept)
                        .map(|at| {
                            let (y, k) = (at / kept, at % kept);
                            (0..dd).map(|mu| s1[mu * n1 + y] * u[mu + dd * k]).sum()
                        })
                        .collect();
                }
                for y in 0..n1 {
                    acc[t * n1 + y] -= g * w[y * kept + k];
                }
            };
            pc::class_energy_each(
                gpu,
                class,
                counts,
                blocks,
                own,
                batch,
                floor,
                span.as_deref_mut(),
                host,
                host_info,
                scratch,
                info,
                &mut each,
            )
            .map_err(|e| e.with_context(format!("{who}: state {m}")))?;
        }
    }
    d.assemble(gpu, counts, host, out)
}

/// A PC class's S₁ over ρ's parts into the head of `region`, `d × n1`
/// row-major, as pc's regrouping builds it over a state's RDMs (the
/// module's table). Enqueue-only.
#[track_caller]
fn s1_of(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    [r1, r2, h]: [Part<'_, f64>; 3],
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = counts.act;
    let (d, n1, _) = pc_shape(class, counts);
    let four = [n; 4];
    let (mut s1, mut work) = split_at_mut(region, d * n1);
    if class == Class::Sir {
        // S₁ = [2 ρ1[q,p]; −ρ1[q,p]], d × 1, as pc's Sir regroups it.
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let to = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(gpu, alpha, (&r1, &dm1_t), 0.0, (&mut s1, &to))?;
        }
        return Ok(());
    }
    gpu.stream().zero(&mut s1)?;
    let from = if class == Class::Sr { r2 } else { h };
    einsum(
        gpu,
        S1,
        &[(from, &four[..])],
        None,
        1.0,
        (&mut s1, &four),
        &mut work,
    )
}

/// Writes the transition density D^PT2 at T `t` over the uniform
/// PC-QD-NEVPT2's first-order wave functions (the module's "Uniform") into
/// `out`, as [`sc_pt2_transition_density`] writes it.
///
/// `pairs` is every ordered pair's entry, `pairs[M n + N]` bra M, ket N,
/// and `h` the model-space Hamiltonian, `n × n` symmetric, as
/// [`super::qd::pc_effective_hamiltonian_uniform`] takes them: each class
/// of Sr, Si and Sir walks its stacked span once over the MO blocks
/// `blocks` on gpu0 at `batch` and `floor`, and each amplitude adds into
/// its block's row t as the walk forms it, so no amplitude is held past
/// its batch. `scratch` and `host` hold [`pc_scratch`]'s doubles and the
/// walks' ([`pc::uniform_scratch`]'s at `batch`), the more of the two,
/// `info` and `host_info` one `i32` each.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::uniform_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ), h their energies.
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     energies: [f64; 2],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     let h = [energies[0], 0.0, 0.0, energies[1]];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     uniform_pt2_transition_density(
///         gpu, counts, blocks, &pairs, &h, &t, Batch::Budget, 0.0, host, host_info, scratch,
///         info, d,
///     )
/// }
/// ```
///
/// # Errors
/// [`sc_pt2_transition_density`]'s `InvalidConfig` for the pairs and T,
/// before anything is enqueued, or an entry omitted, h not `n × n`, not
/// finite or not symmetric, or `scratch` or `host` under [`pc_scratch`]'s;
/// the uniform walk's ([`super::qd::pc_effective_hamiltonian_uniform`]'s),
/// with the class in its context; a contraction's or a copy's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n && p.dm2.len() == n.pow(4) && p.delta.len() == n * n
    }),
    "every given entry's dm1 and δ are n_act² and its dm2 n_act⁴"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the blocks, the pairs, h, T, the batch and floor, the four tenants and the result"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "an h that is not symmetric to the bit is refused"
)]
pub fn uniform_pt2_transition_density<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    h: &[f64],
    t: &[f64],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let who = "nevpt2::uniform_pt2_transition_density";
    let (ns, a, _, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    let given: Vec<&EnergyInputs<'_>> = pairs.iter().flatten().collect();
    if given.len() != ns * ns {
        return Err(Error::config(format!(
            "{who}: {} of the {} entries are given; the uniform solve reads every pair",
            given.len(),
            ns * ns
        )));
    }
    if h.len() != ns * ns || h.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "{who}: h is {} finite numbers, a matrix over the {ns} states",
            h.len()
        )));
    }
    if let Some((i, j)) = (0..ns)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .find(|&(i, j)| h[i * ns + j] != h[j * ns + i])
    {
        return Err(Error::config(format!(
            "{who}: h is not symmetric at ({i}, {j}): {} against {}",
            h[i * ns + j],
            h[j * ns + i]
        )));
    }
    let n = counts.act;
    let (need, pinned) = pc_scratch(counts)?;
    let host_len = host.as_ref().map_or(0, H::len);
    if scratch.len() < need || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes beside its walks",
            scratch.len()
        )));
    }
    // a′ = Vᵀ a in h's eigenframe, the walk's kets', row-major.
    let (_, _, v) = pc::frame(h, ns);
    let a: Vec<f64> = (0..ns * ns)
        .map(|at| {
            let (k, nn) = (at / ns, at % ns);
            (0..ns).map(|m| v[m + ns * k] * a[m * ns + nn]).sum()
        })
        .collect();
    let live: Vec<bool> = (0..ns)
        .map(|k| a[k * ns..(k + 1) * ns].iter().any(|&w| w != 0.0))
        .collect();
    // Each class's S₁(ρ^(k,M′)) at [k ns + M′], read back before the walks
    // take the scratch; empty for a dead k.
    let mut s1s: [Vec<Vec<f64>>; 3] = CLASSES.map(|_| (0..ns * ns).map(|_| Vec::new()).collect());
    for (k, mp) in (0..ns * ns).map(|at| (at / ns, at % ns)) {
        if !live[k] {
            continue;
        }
        let (mut one, mut region) = split_at_mut(scratch, rho_len(n));
        let row = mp * ns..(mp + 1) * ns;
        let weights = &a[k * ns..(k + 1) * ns];
        rho(
            gpu,
            n,
            (weights, &pairs[row]),
            first.delta,
            &mut one,
            &mut region,
        )?;
        let rho_k = parts(&one, 0, n);
        for (b, class) in CLASSES.into_iter().enumerate() {
            if has(class, counts) {
                let (dd, n1, _) = pc_shape(class, counts);
                s1_of(gpu, class, counts, rho_k, &mut region)?;
                s1s[b][k * ns + mp] = read(gpu, host, &part(&region, 0, dd * n1))?;
            }
        }
    }
    let mut d = Blocks::new(counts);
    for (b, (class, s1)) in CLASSES.into_iter().zip(&s1s).enumerate() {
        if !has(class, counts) {
            continue;
        }
        let (dd, n1, _) = pc_shape(class, counts);
        let acc = &mut d.0[b];
        // W^k = Σ_M′ S₁(ρ^(k,M′))ᵀ U_M′, row-major n1 × m, formed at ket
        // k's first amplitude, U column-major (ns dd) × m.
        let mut w: Vec<Vec<f64>> = (0..ns).map(|_| Vec::new()).collect();
        let mut each = |u: &[f64], k: usize, t: usize, l: usize, g: f64| {
            if !live[k] {
                return;
            }
            let dim = ns * dd;
            let kept = u.len() / dim;
            if w[k].is_empty() {
                w[k] = (0..n1 * kept)
                    .map(|at| {
                        let (y, l) = (at / kept, at % kept);
                        (0..ns)
                            .map(|mp| {
                                let s1 = &s1[k * ns + mp];
                                (0..dd)
                                    .map(|mu| s1[mu * n1 + y] * u[mp * dd + mu + dim * l])
                                    .sum::<f64>()
                            })
                            .sum()
                    })
                    .collect();
            }
            for y in 0..n1 {
                acc[t * n1 + y] -= g * w[k][y * kept + l];
            }
        };
        pc::uniform_class_each(
            gpu,
            class,
            counts,
            blocks,
            &given,
            (h, false),
            batch,
            floor,
            host,
            host_info,
            scratch,
            info,
            Some(&mut each),
        )
        .map_err(|e| e.with_context(format!("{who}: {class:?}")))?;
    }
    d.assemble(gpu, counts, host, out)
}

/// Below this H_eff gap a coupling divided by it is refused without
/// `mult_ediff` (`docs/nevpt2_gradient.md`, "The coupling").
const HEFF_GAP: f64 = 1e-10;

/// QD states P and Q's coupling matrices over the roots, from H_eff (the
/// module's "The interstate coupling h_PQ"): [`pair`]'s.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// (P, Q), bra and ket.
    pub states: (usize, usize),
    /// W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ), `n²`, `W_MN` at `M + n N`: of trace
    /// 0 at P ≠ Q, u_P u_Pᵀ at P = Q.
    pub w: Vec<f64>,
    /// T^PQ = ½ (R_P R_Qᵀ − R_Q R_Pᵀ), in W's layout, exactly
    /// antisymmetric: `fb_mcscf::nac`'s T.
    pub t: Vec<f64>,
    /// E_Q − E_P, H_eff's eigenvalues: d^NEV's divisor.
    pub ediff: f64,
    /// |E_Q − E_P|, `nac.json`'s `heff_gap`.
    pub heff_gap: f64,
}

impl Pair {
    /// The smallest gap |E_N − E_M| over the CASSCF roots' pairs T^PQ
    /// couples (T^PQ_MN ≠ 0), at the roots' `energies`: d^CAS's and
    /// d^PT2's Z-vectors are solved at `fb_mcscf::nac::tolerance` of it;
    /// infinite when T^PQ couples none (P = Q).
    ///
    /// ```
    /// use fb_mrpt::nevpt2::nac::pair;
    ///
    /// let (s, c) = (0.6_f64, 0.8_f64);
    /// let r = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
    /// let one = pair(&[-1.0, -0.5, -0.2], &r, (0, 1), false).unwrap();
    /// // T^01 couples roots 0 and 1 alone: root 2 is apart from both.
    /// assert_eq!(one.root_gap(&[-1.0, -0.75, -0.7]).unwrap(), 0.25);
    /// assert!(one.root_gap(&[-1.0, -1.0 + 1e-9, -0.7]).is_err());
    /// ```
    ///
    /// # Errors
    /// `Numerical` naming both roots for two that T^PQ couples under 1e-8
    /// hartree apart, or whose gap is not finite (`docs/nevpt2_gradient.md`,
    /// "The coupling").
    #[debug_requires(eq!(self.t.len(), energies.len() * energies.len()), "an energy a root")]
    pub fn root_gap(&self, energies: &[f64]) -> Result<f64> {
        let n = energies.len();
        let mut smallest = f64::INFINITY;
        for m in 0..n {
            for k in m + 1..n {
                if self.t[m + n * k] == 0.0 && self.t[k + n * m] == 0.0 {
                    continue;
                }
                let gap = (energies[k] - energies[m]).abs();
                if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                    return Err(Error::numerical(format!(
                        "nevpt2 coupling: CASSCF roots {m} and {k}, which T^PQ of QD states {} \
                         and {} couples, are {gap:.3e} hartree apart, under {ROOT_GAP_FLOOR:.0e}",
                        self.states.0, self.states.1
                    )));
                }
                smallest = smallest.min(gap);
            }
        }
        Ok(smallest)
    }

    /// h_PQ's Z-vector tolerance at `[casscf] response_tolerance`:
    /// `fb_mcscf::nac::tolerance` of the gap, h_PQ divided by it after the
    /// solve; at P = Q, a state's, `response_tolerance` itself.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::nac::pair;
    ///
    /// let r = [1.0, 0.0, 0.0, 1.0];
    /// assert_eq!(pair(&[-1.0, -0.75], &r, (0, 1), false).unwrap().tolerance(1e-10), 0.25e-10);
    /// assert_eq!(pair(&[-1.0, -0.75], &r, (1, 1), false).unwrap().tolerance(1e-10), 1e-10);
    /// ```
    #[must_use]
    pub fn tolerance(&self, response_tolerance: f64) -> f64 {
        if self.states.0 == self.states.1 {
            response_tolerance
        } else {
            fb_mcscf::nac::tolerance(response_tolerance, self.ediff)
        }
    }
}

/// Returns the [`Pair`] of QD states `p` and `q` from H_eff's
/// `eigenvalues` and `eigenvectors` R, `mult_ediff` the coupling's `[nac]
/// mult_ediff`.
///
/// R's column k is at `k n`, as `nevpt2::state`'s quasi-degenerate step
/// leaves them. W^PQ and T^PQ are each element's two products, so at P = Q
/// W^PQ is [`state`]'s W bit for bit and T^PQ zero.
///
/// ```
/// use fb_mrpt::nevpt2::lagrangian::state;
/// use fb_mrpt::nevpt2::nac::pair;
///
/// let (s, c) = (0.6_f64, 0.8_f64);
/// let (e, r) = ([-1.0, -0.5], [c, s, -s, c]);
/// let one = pair(&e, &r, (0, 1), false).unwrap();
/// assert_eq!(one.w[0] + one.w[3], 0.0); // tr W^PQ = R_Pᵀ R_Q = 0
/// assert_eq!((one.t[2], one.t[1]), (0.5, -0.5));
/// assert_eq!(one.ediff, 0.5);
/// assert_eq!(pair(&e, &r, (1, 1), false).unwrap().w, state(&e, &r, 1).unwrap().0);
/// assert!(pair(&[-1.0, -1.0 + 1e-11], &r, (0, 1), false).is_err());
/// ```
///
/// # Errors
/// `Unsupported` naming both states and `mult_ediff` for P ≠ Q under
/// 1e-10 hartree apart without it; [`state`]'s for P and for Q,
/// `Numerical` naming both states for one within 1e-8 hartree of another
/// (R_P has no derivative there), or an eigenvalue not finite.
#[debug_requires(
    le!(1, eigenvalues.len()) && lt!(p, eigenvalues.len()) && lt!(q, eigenvalues.len()),
    "a state, and P and Q among them"
)]
#[debug_requires(
    eq!(eigenvectors.len(), eigenvalues.len() * eigenvalues.len()),
    "an eigenvector a state"
)]
pub fn pair(
    eigenvalues: &[f64],
    eigenvectors: &[f64],
    (p, q): (usize, usize),
    mult_ediff: bool,
) -> Result<Pair> {
    let n = eigenvalues.len();
    let ediff = eigenvalues[q] - eigenvalues[p];
    let heff_gap = ediff.abs();
    if p != q && !mult_ediff && (heff_gap.is_nan() || heff_gap < HEFF_GAP) {
        return Err(Error::unsupported(format!(
            "nevpt2 coupling: QD states {p} and {q} are {heff_gap:.3e} hartree apart, under \
             {HEFF_GAP:e}: h_PQ / (E_Q − E_P) is not taken there without [nac] mult_ediff"
        )));
    }
    state(eigenvalues, eigenvectors, p)?;
    state(eigenvalues, eigenvectors, q)?;
    let (up, uq) = (
        &eigenvectors[p * n..(p + 1) * n],
        &eigenvectors[q * n..(q + 1) * n],
    );
    // Element (r, s) at r + n s: its two products, so W^PP is u_P u_Pᵀ.
    let products = |at: usize| {
        let (r, s) = (at % n, at / n);
        (up[r] * uq[s], uq[r] * up[s])
    };
    let w = (0..n * n)
        .map(|at| {
            let (pq, qp) = products(at);
            0.5 * (pq + qp)
        })
        .collect();
    let t = (0..n * n)
        .map(|at| {
            let (pq, qp) = products(at);
            0.5 * (pq - qp)
        })
        .collect();
    Ok(Pair {
        states: (p, q),
        w,
        t,
        ediff,
        heff_gap,
    })
}

/// Assembles the QD-NEVPT2 coupling d_PQ on the host from the CASSCF's
/// `df_gradient`'s passes (`docs/nevpt2_gradient.md`, "The coupling"),
/// `n_atom × 3` at `3 A + k`.
///
/// It is the passes' terms by [`fb_mcscf::nac::numerators`] over `sets`
/// (the orbital basis, the aux basis and the molecule), at the caller's
/// `one_electron` terms where it has them, each piece's CSF term by
/// [`fb_mcscf::nac::csf_term`] at its basis-motion matrix (d^CAS's, then
/// d^PT2's, `n_ao²` each), and the total by [`fb_mcscf::nac::combine`] at
/// E_Q − E_P `ediff` and `options` (`mult_ediff`, `use_etfs`).
///
/// With one pass, the summed functional's h_PQ + (E_Q − E_P) (d^CAS +
/// d^PT2), it is `numerator`. With three, h_PQ's, d^CAS's and d^PT2's
/// (`[nac] pieces`), `pieces` gets h_PQ, d^CAS and d^PT2, the last two with
/// their CSF terms, and `numerator` their sum as the one pass's. `csf` gets
/// both CSF terms' sum and `total` the coupling. The integrals' rayon tasks
/// run in the pool this is called in.
#[debug_requires(
    (passes.len() == 1 && pieces.is_empty()) || (passes.len() == 3 && pieces.len() == 3 * total.len()),
    "one pass, or three with the three pieces"
)]
#[debug_requires(
    eq!(numerator.len(), total.len()) && eq!(csf.len(), total.len())
        && eq!(motion.0.len(), motion.1.len()),
    "the numerator, the CSF terms and the total n_atom × 3, a matrix a piece"
)]
#[expect(
    clippy::type_complexity,
    reason = "each pass's four arrays, as the CASSCF's df_gradient's output hands them"
)]
pub fn coupling(
    sets: (&BasisSet, &BasisSet, &fb_basis::molecule::Molecule),
    passes: &[(&[f64], &[f64], &[f64], &[f64])],
    one_electron: Option<&[[&[f64]; 3]]>,
    motion: (&[f64], &[f64]),
    (ediff, options): (f64, (bool, bool)),
    (total, numerator, csf, pieces): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let len = total.len();
    if pieces.is_empty() {
        fb_mcscf::nac::numerators(sets, passes, one_electron, numerator);
    } else {
        fb_mcscf::nac::numerators(sets, passes, one_electron, pieces);
        numerator.copy_from_slice(&pieces[..len]);
    }
    fb_mcscf::nac::csf_term(sets.0, motion.0, csf);
    // d^PT2's CSF term in the total, until the combine.
    fb_mcscf::nac::csf_term(sets.0, motion.1, total);
    if !pieces.is_empty() {
        let (cas, pt2) = pieces[len..].split_at_mut(len);
        for i in 0..len {
            numerator[i] += ediff * (cas[i] + pt2[i]);
            cas[i] += csf[i];
            pt2[i] += total[i];
        }
    }
    for (c, pt2) in csf.iter_mut().zip(&total[..]) {
        *c += pt2;
    }
    fb_mcscf::nac::combine(total, (numerator, csf), ediff, options);
}

/// Adds `[nac] pieces = false`'s summed functional, one solve in place of
/// two, into h_PQ's `into` (the module's "The summed functional", which
/// the fold equals).
///
/// It is the one Z-vector of d^CAS's and d^PT2's summed right-hand side,
/// `summed`, its Z and z on gpu0, then its Θ (every pair), pair
/// coefficients P and u on the host, added at E_Q − E_P `ediff` into
/// h_PQ's `into`: its Z and z, then its Θ, ζ's pair matrix (P's layout)
/// and mix (u's). Z and z come down through `host`, which is handed back.
///
/// # Errors
/// A read's failure.
#[debug_requires(
    le!(into.0.0.len(), summed.0.0.len()) && le!(into.0.1.len(), summed.0.1.len())
        && eq!(summed.1.0.len(), into.1.0.len()) && eq!(summed.1.1.len(), into.1.1.len())
        && eq!(summed.1.2.len(), into.1.2.len()),
    "the summed piece holds h_PQ's Z, z, Θ, pair matrix and mix"
)]
#[expect(
    clippy::type_complexity,
    reason = "the summed piece's five multipliers, and h_PQ's, as the pass takes them"
)]
pub fn sum_pieces<H>(
    gpu: &GpuResources,
    ediff: f64,
    summed: ((Part<'_, f64>, Part<'_, f64>), (&[f64], &[f64], &[f64])),
    host: H,
    into: (
        (&mut [f64], &mut [f64]),
        (&mut [f64], &mut [f64], &mut [f64]),
    ),
) -> Result<H>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let ((z_o, z_c), (theta, pairs, mix)) = into;
    let ((o, c), (piece_theta, piece_pairs, u)) = summed;
    let mut host = host;
    for (from, to) in [(o, &mut *z_o), (c, &mut *z_c)] {
        let len = to.len();
        host = turn_read!(gpu.stream().download(host, &part(&from, 0, len))?)?;
        (to.iter_mut().zip(&host[..len])).for_each(|(z, p)| *z += ediff * p);
    }
    for (to, from) in [
        (&mut *theta, piece_theta),
        (&mut *pairs, piece_pairs),
        (&mut *mix, u),
    ] {
        (to.iter_mut().zip(from)).for_each(|(z, p)| *z += ediff * p);
    }
    Ok(host)
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::pair;

    /// The coupling's two refusals (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): P ≠ Q under 1e-10 hartree apart is
    /// `Unsupported` naming both and `mult_ediff` without it; with it, or
    /// P or Q within 1e-8 of any state, `Numerical` naming the two states.
    #[test]
    fn a_degenerate_coupling_is_refused_unsupported_or_numerical() {
        let r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), false).expect_err("gap 5e-11");
        assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
        assert!(
            e.to_string().contains("QD states 0 and 1") && e.to_string().contains("mult_ediff"),
            "{e}"
        );
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), true).expect_err("mult_ediff");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 0 and 1"), "{e}");
        // P and Q apart, but Q within 1e-8 of a third state.
        let e = pair(&[-1.0, -0.5, -0.5 + 5e-9], &r, (0, 1), false).expect_err("Q near 2");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 1 and 2"), "{e}");
        assert!(pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).is_ok());
    }

    /// d^CAS's and d^PT2's refusal (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): two CASSCF roots T^PQ couples
    /// within 1e-8 hartree are `Numerical` naming both, two it does not
    /// couple are taken, and the root gap is the smallest coupled one.
    #[test]
    fn two_coupled_roots_within_1e_8_are_refused_naming_both() {
        // R mixes roots 1 and 2 into QD states 1 and 2; state 0 is root 0.
        let (s, c) = (0.6_f64, 0.8_f64);
        let r = [1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c];
        let mixed = pair(&[-1.0, -0.5, -0.25], &r, (1, 2), false).unwrap();
        let e = mixed
            .root_gap(&[-1.0, -0.5, -0.5 + 5e-9])
            .expect_err("roots 1 and 2 coupled");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 1 and 2"), "{e}");
        // Roots 0 and 1 that close, but T^12 couples neither with the other.
        let gap = mixed.root_gap(&[-0.5, -0.5 + 5e-9, -0.25]).unwrap();
        assert!((gap - 0.25).abs() < 1e-8, "{gap}");
        let apart = pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).unwrap();
        // T^01 couples root 0 with roots 1 and 2: the smaller gap.
        assert_eq!(apart.root_gap(&[-1.0, -0.5, -0.75]).unwrap(), 0.25);
        let own = pair(&[-1.0, -0.5, -0.25], &r, (0, 0), false).unwrap();
        assert_eq!(own.root_gap(&[-1.0, -1.0, -1.0]).unwrap(), f64::INFINITY);
    }
}
