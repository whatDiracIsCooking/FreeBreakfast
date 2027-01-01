//! Builds the uniform solve's stacked pencil and every root's right-hand side.
//!
//! # The uniform solve
//!
//! The uniform PC-QD-NEVPT2 (`tools/emit/qd_nevpt2_uniform.py`, its
//! RDM-level solve and the union brute force over every determinant it is
//! checked against) takes one perturber space for all n roots, the union of
//! their contracted functions, so H_eff's eigenvalues do not move under a
//! rotation of the roots. Per class with an active index every ordered
//! pair (M, M′)'s S, S₁ and Dyall block K^(M,M′) = ⟨M|μ† [H_act, ν]|M′⟩
//! are built by [`make_transition`] at ⟨M|M′⟩ = δ and stacked over the
//! compound index (M μ) into the `n d × n d` metric and
//! `A = K + S (h ⊗ 1_d)`, h the model-space Hamiltonian less its mean
//! diagonal (a shift that moves ω and every E_N alike). The one pencil is
//! the solve's above at `n d`: both symmetrized, S cut at
//! `max(1e-13, 100 ε √(n d), floor)`, `A U = S U ω`. Each root N's
//! right-hand side stacks the pairs' transition metrics over the span,
//! `T_N = Σ_M′ S^(M′,N)ᵀ U_M′` and `t1_N` alike, so one walk of a class's
//! slabs contracts every root's `y`, and
//!
//! ```text
//! C_MN = −c Σ_t Σ_λ y_{M,tλ} y_{N,tλ} / (ω_λ + Δ_t − E_N)
//! ```
//!
//! Sijr's and Srsi's `2 direct − exchange` as a transition entry's. With
//! h not diagonal, the frame-covariant form: `h = V e Vᵀ`, every T mixed
//! by V (`T′_N = Σ_M V_MN T_M`), C′ over the energies e, and `C = V C′
//! Vᵀ`. Sijrs has no active index: its C is its SC energy times 1_n. The
//! block restriction, one solve a ket over its own span `{N}`, is the
//! conventional theory above. A ket's poles are refused as a state's own
//! walk refuses them, over its own `y` and denominators at the span's
//! `n d`, but for a mode whose `y_{N,tλ}` (and its exchange partner's) is
//! at most `100 ε √(n d)` of the tuple's largest `|y_N|`: a mode built on
//! another root has `y_N` zero while `ω_λ + Δ_t − E_N` may cross zero, so
//! it is skipped, in the poles and in C. The walk is the private `uniform_class`'s, its scratch
//! [`uniform_scratch`]'s; QD's call is
//! [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`].
//!
//! A class's scratch holds every root's T (`d × n d` at most, one (n d)²
//! in all) and t1, and the stacked S, A and B (three (n d)²) and S₁,
//! through the solve and the walk; past them the largest of a pair's
//! build, the pencil's and the walk's. The pencil reads S and A in place,
//! at the stack's leading dimension, and its matrices are three (n d)² by
//! their lifetimes: S's eigenvectors, then A X once X is formed, then U
//! once A′ is; A symmetrized, then A′ and its eigenvectors W; and X, read
//! to the end. The rest is three vectors and syevd's work at n d.

use std::ops::DerefMut;

use fb_core::dense::jacobi;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, RIGHT,
    part, part_mut, split_at_mut, syevd_lwork,
};
use fb_recipes::einsum::{Block, permute};

use super::super::sc;
use super::h1e_v_dims;
use super::plan::Plan;
use super::walk::intermediate;
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::class_solve::{Solved, Walk, dispatch, matrices, regroup_scratch, relative_cut};
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::{Intermediate, einsum_scratch, make_transition};

/// A class's uniform solve over `roots` states (the module's "The uniform
/// solve") at a batch of `width`, 0 the whole extent: every root's T and
/// t1 at up to `n d` kept modes, then the stacked S, A, the right-hand
/// sides' metric B and S₁, then the largest of one pair's build, the
/// solve's matrices and the walk's.
fn uniform_plan(
    class: Class,
    counts: &Counts,
    roots: usize,
    width: usize,
    lwork: usize,
) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if class == Class::Sijrs || tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let big = roots * d;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let pair = made + build.max(3 * d * d + d * n1 + regroup_scratch(class, n)?);
    let solve = 3 * big * big + 3 * big + lwork;
    let stacked = 3 * big * big + roots * big * n1;
    let held = roots * (d + n1) * big;
    let y = roots * shares(class) * tuples(class, counts, step) * big;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, big);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, big)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, big)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: held + stacked + pair.max(solve).max(walk),
        pinned: big.max(y),
    })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`] takes over `counts` and
/// `roots` states at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to `roots` times the largest basis, `roots ·
/// max(n_act³, 2 n_act²)`: the most of the eight classes', each taking the
/// one scratch in turn. A class's is every root's T and t1 at up to `roots
/// · d` kept modes, the stacked S, A and right-hand-side metric (`(roots
/// d)²` each) and S₁, then the largest of one pair's intermediates and
/// regrouping, the solve's (three `(roots d)²` matrices, three vectors and
/// the work) and the walk's (its slabs, every root's `y` and their
/// contraction); pinned, the larger of `roots d` and every root's `y`.
/// Sijrs's is `sc::scratch`'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::{class_energies_scratch, uniform_scratch};
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = uniform_scratch(&counts, 1, Batch::Width(0), 64).unwrap();
/// let two = uniform_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(one.0 < two.0);
/// assert!(class_energies_scratch(&counts, Batch::Width(0), 64).unwrap().0 < two.0);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn uniform_scratch(
    counts: &Counts,
    roots: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sc::scratch(class, counts, batch)?
        } else {
            let p = uniform_plan(class, counts, roots, width, lwork)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// The step of `class`'s uniform walk over `roots` states at `batch` over
/// `scratch` and `host`, [`uniform_plan`]'s at syevd's work over every
/// order up to `roots d`.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the plan's, or a
/// contraction past the BLAS's 32-bit dispatch.
pub(super) fn uniform_step<H: HostSliceMut<f64>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    roots: usize,
    batch: Batch,
    host: &Option<H>,
    scratch: &impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let d = sizes(class, counts).0;
    let lwork = syevd_lwork(1..=roots * d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let plan_at = |w: usize| uniform_plan(class, counts, roots, w, lwork);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let extent = sizes(class, counts).1;
            widest_in(1, extent.max(1), |w| {
                plan_at(w).is_ok_and(|p| p.device <= scratch.len() && p.pinned <= host_len)
            })
            .unwrap_or(1)
        }
    };
    let plan = plan_at(width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: the uniform solve's scratch is {} doubles and its host end {}, \
             under the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    Ok(plan.step)
}

/// `matrices(class)` of the pair `inputs` at `overlap` = ⟨I|J⟩ into the
/// head of `made` by [`make_transition`], each after those it reads;
/// `region` their scratch.
#[track_caller]
pub(in crate::nevpt2) fn make_pair(
    gpu: &GpuResources,
    n: usize,
    class: Class,
    (inputs, overlap): (&EnergyInputs<'_>, f64),
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let built = matrices(class);
    let mut at = 0;
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .scan(0, |offset, &b| {
                *offset += b.len(n);
                Some((b, part(&done, *offset - b.len(n), b.len(n))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(n));
        make_transition(gpu, which, n, (inputs, overlap), &earlier, &mut out, region)?;
        at += which.len(n);
    }
    Ok(())
}

/// Each pair's S, K and S₁ of `class` (`pairs[M n + N]` bra M, ket N, at
/// ⟨M|N⟩ = δ) into the stacked S, A = K + S (h ⊗ 1), B = S (V ⊗ 1) and
/// S₁ (V ⊗ 1) (the module's "The uniform solve"), each `n d × n d`
/// row-major but S₁, row-major `n × n d × n1`, its slab N the stack over
/// M of `Σ_M′ V_M′N S₁^(M,M′)`; `h` is h′ and `v` its eigenvectors
/// ([`frame`]'s), `region` a pair's build, its regrouping and a `d²`
/// temporary. Enqueue-only.
#[expect(
    clippy::too_many_arguments,
    reason = "the pairs, h′ and V, the four stacked matrices, the region and the host ends"
)]
#[track_caller]
pub(in crate::nevpt2) fn stack<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    pairs: &[&EnergyInputs<'_>],
    (h, v): (&[f64], &[f64]),
    (s_all, a_all, b_all, s1_all): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    region: &mut impl DeviceSliceMut<f64>,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let roots = pairs.len().isqrt();
    let n = counts.act;
    let d = sizes(class, counts).0;
    let n1 = n1(class, n);
    let big = roots * d;
    let made_len: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let on = gpu.stream();
    on.zero(&mut *a_all)?;
    on.zero(&mut *b_all)?;
    if n1 > 0 {
        on.zero(&mut *s1_all)?;
    }

    // Each pair's S, K and S₁ into the stacked S, A = K + S (h ⊗ 1),
    // B = S (V ⊗ 1) and S₁ (V ⊗ 1), the last one row-major
    // `roots × big × n1`, its slab N the stack over M of S₁^(M,N).
    let at = |x: usize, y: usize| Block::of(&[big, big], &[x * d, y * d], &[d, d]);
    let whole = Block::whole(&[d, d]);
    for a in 0..roots {
        for b in 0..roots {
            let pair = pairs[a * roots + b];
            let overlap = if a == b { 1.0 } else { 0.0 };
            let (mut made, mut tail) = split_at_mut(&mut *region, made_len);
            make_pair(gpu, n, class, (pair, overlap), &mut made, &mut tail)?;
            let made = part(&made, 0, made_len);
            let get = |which: Intermediate| intermediate(matrices(class), n, &made, which);
            let (mut s, mut tail) = split_at_mut(&mut tail, d * d);
            let (mut k, mut tail) = split_at_mut(&mut tail, d * d);
            let (mut s1, mut tail) = split_at_mut(&mut tail, d * n1);
            let (mut tmp, mut work) = split_at_mut(&mut tail, d * d);
            let walk = Walk {
                gpu,
                counts,
                inputs: pair,
                host: &mut *host,
                host_info: &mut *host_info,
            };
            walk.regroup(
                class,
                &get,
                true,
                (&mut s, &mut k, &mut s1),
                &mut tmp,
                &mut work,
            )?;
            permute(gpu, 1.0, (&s, &whole), 0.0, (&mut *s_all, &at(a, b)))?;
            permute(gpu, 1.0, (&k, &whole), 1.0, (&mut *a_all, &at(a, b)))?;
            for c in 0..roots {
                let (hbc, vbc) = (h[b * roots + c], v[c * roots + b]);
                if hbc != 0.0 {
                    permute(gpu, hbc, (&s, &whole), 1.0, (&mut *a_all, &at(a, c)))?;
                }
                if vbc != 0.0 {
                    permute(gpu, vbc, (&s, &whole), 1.0, (&mut *b_all, &at(a, c)))?;
                    if n1 > 0 {
                        let to = Block::of(&[roots, big, n1], &[c, a * d, 0], &[1, d, n1]);
                        let from = Block::whole(&[1, d, n1]);
                        permute(gpu, vbc, (&s1, &from), 1.0, (&mut *s1_all, &to))?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Every root's right-hand side against the span's solve U (`dim × m`
/// column-major, its rows the stack's from `s0 d`, `dim` its rows' count):
/// `T_r = Bᵀ U` over B's column block r and `t1_r = S₁ᵀ U` over S₁'s slab
/// r, the stacked `b_all` and `s1_all` of [`stack`], into `ts` (`d × m`
/// row-major a root, one after another) and `t1s` (`n1 × m` a root).
/// Enqueue-only.
#[track_caller]
pub(in crate::nevpt2) fn right_sides(
    gpu: &GpuResources,
    class: Class,
    (d, roots): (usize, usize),
    (u, s0, m): (Part<'_, f64>, usize, usize),
    (b_all, s1_all): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (ts, t1s): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let big = roots * d;
    let dim = u.len() / m.max(1);
    let n1 = s1_all.len() / big.max(1) / roots.max(1);
    let (di, mi, dimi, bigi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, dim)?,
        dispatch(class, big)?,
    );
    for r in 0..roots {
        // T_r = Bᵀ U over the span's rows of B's column block r:
        // row-major B's column-major view at (s0 d, r d) is that
        // block's transpose, of leading dimension `big`.
        let from = s0 * d * big + r * d;
        let b = part(b_all, from, b_all.len() - from);
        let mut t = part_mut(ts, r * d * m, d * m);
        gpu.gemm(
            OP_T, OP_T, mi, di, dimi, 1.0, &u, dimi, &b, bigi, 0.0, &mut t, mi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let from = (r * big + s0 * d) * n1;
            let s1 = part(s1_all, from, dim * n1);
            let mut t1 = part_mut(t1s, r * n1 * m, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, dimi, 1.0, &u, dimi, &s1, n1i, 0.0, &mut t1, mi,
            )?;
        }
    }
    Ok(())
}

/// h less its mean diagonal, h′, and its eigenframe, `(h′, e, V)`, V
/// column-major `n × n` with column k the eigenvector of `e[k]`:
/// `(diag h′, 1)` when h is diagonal. The shift moves ω and every E_N by
/// the same constant, so ω − E_N does not, and A's S h term rounds at the
/// roots' spread, not at their total energies.
pub(in crate::nevpt2) fn frame(h: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let shift = (0..n).map(|k| h[k * (n + 1)]).sum::<f64>() / n as f64;
    let h: Vec<f64> = (0..n * n)
        .map(|at| h[at] - if at % (n + 1) == 0 { shift } else { 0.0 })
        .collect();
    let diagonal = (0..n * n).all(|at| at % (n + 1) == 0 || h[at] == 0.0);
    let mut a = h.clone();
    let mut v: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    if diagonal {
        for k in 0..n {
            v[k * (n + 1)] = 1.0;
        }
    } else {
        jacobi(&mut a, &mut v, n);
    }
    let e = (0..n).map(|k| a[k * (n + 1)]).collect();
    (h, e, v)
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// The stacked pencil's solve (the module's "The uniform solve"): the
    /// `dim × dim` block at `from` of the stacked `s` and `a`, of leading
    /// dimension `ld`, symmetrized, S cut at `max(1e-13, 100 ε √dim,
    /// floor)` of its largest eigenvalue, `A′ = Xᵀ A X = W ω Wᵀ` and
    /// `U = X W`, left `dim × m` column-major at the head of `region`,
    /// which takes three `dim²` matrices, three vectors and syevd's work;
    /// ω, ascending, and the cut read back, U not.
    #[track_caller]
    pub(in crate::nevpt2) fn pencil(
        &mut self,
        class: Class,
        (s, a, (from, ld)): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            (usize, usize),
        ),
        dim: usize,
        floor: f64,
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let gpu = self.gpu;
        let (di, ldi) = (dispatch(class, dim)?, dispatch(class, ld)?);
        let d2 = dim * dim;
        let (mut v, mut rest) = split_at_mut(region, d2);
        let (mut a_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (mut x, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, dim);
        let (mut omega, mut rest) = split_at_mut(&mut rest, dim);
        let (mut inv, mut work) = split_at_mut(&mut rest, dim);

        // Read in place: the block's column-major view at `ld` is its
        // transpose, which the symmetrization does not see. A `geam`, not
        // `fb_recipes::symmetrize`: the block's leading dimension is `ld`.
        let s = part(s, from, s.len() - from);
        let a = part(a, from, a.len() - from);
        gpu.geam(OP_N, OP_T, di, di, 0.5, &s, ldi, 0.5, &s, ldi, &mut v, di)?;
        gpu.geam(
            OP_N, OP_T, di, di, 0.5, &a, ldi, 0.5, &a, ldi, &mut a_sym, di,
        )?;

        self.eigensolve(class, dim, &mut v, &mut sigma, &mut work, info)?;
        let sigma = self.eigen(class, "stacked metric", &sigma, info)?;
        let s_max = sigma[dim - 1];
        if s_max.is_nan() || s_max <= 0.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its stacked metric has no positive eigenvalue (the \
                 largest is {s_max:e})"
            )));
        }
        let cut = relative_cut(dim, floor) * s_max;
        let dropped = sigma.iter().take_while(|&&e| e <= cut).count();
        let m = dim - dropped;
        if m == 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its cut at {cut:e} drops every mode of its stacked metric"
            )));
        }
        let mi = dispatch(class, m)?;
        let kept = &sigma[dropped..];
        let mut inv = part_mut(&mut inv, 0, m);
        self.put(&mut inv, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&v, dropped * dim, dim * m);
        // Not `Eigensolver::inverse_root`: its cut and its σ^−½ are the
        // host's, from the eigenvalues already read.
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv, &mut x, di)?;
        // A X over the eigenvectors, then A′ = W over A's symmetrization,
        // then U over A X; not `fb_recipes::congruence`, whose out cannot
        // be A's own storage.
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &a_sym, di, &x, di, 0.0, &mut v, di,
        )?;
        let mut w = part_mut(&mut a_sym, 0, m * m);
        gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &x, di, &v, di, 0.0, &mut w, mi)?;
        let mut omega = part_mut(&mut omega, 0, m);
        self.eigensolve(class, m, &mut w, &mut omega, &mut work, info)?;
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &x, di, &w, mi, 0.0, &mut v, di)?;
        let omega = self.eigen(class, "stacked pencil over the kept metric", &omega, info)?;
        Ok(Solved {
            lambda: omega,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / s_max
            } else {
                0.0
            },
            kept: sigma[dropped] / s_max,
            u: Vec::new(),
        })
    }
}
