//! Holds the couplings through f_ia (`docs/caspt2.md`, "The couplings
//! through f_ia"; `docs/caspt2/caspt2.tex`, "The couplings through f_ia").
//!
//! They are Si–Sijr, Sr–Srsi and Sir–Sijrs, each pair's H0 block acting on
//! one class's amplitudes into the other's σ, either way ([`sigma`]), over
//! the scratch [`sigma_scratch`] sizes.
//!
//! **The amplitudes** of a class are `ClassEnergy`'s layout
//! (`super::classes`): its tuples in PC's order, then `m` over U's
//! columns, U `d × m` column-major, so the class's first-order function
//! is `Σ_tk y_tk Σ_λ U_λk Ω_tλ` over its raw functions Ω_tλ, the oracle's
//! at PC's labels. Every ordered tuple is its own row, as PC walks them,
//! so a pair's functions may repeat; σ is the covariant side,
//! `σ_tk = ⟨Ω_t U_k|F̂|Ψ⟩`, and `⟨y_P, σ(y_Q)⟩ = ⟨y_Q, σ(y_P)⟩` as plain
//! dot products. The tuples are (i) for Si, (a) for Sr, (r, j, i) for
//! Sijr with i the core the active label leaves, (r, s, i) for Srsi with
//! r the virtual i fills, (r, i) for Sir, and (i, r, j, s) for Sijrs, its
//! function `E_ri E_sj`, which has no U (`m = 1`).
//!
//! **A paired class** (Sijr, Srsi, Sijrs) holds its ± coordinates
//! ([`super::classes::paired`]), over the same U, and a per-tuple σ wraps
//! as `σ_± = Tᵀ σ T` on the host: its amplitudes go in as
//! [`Paired::to_tuples`](super::classes::Paired::to_tuples) of its `z`,
//! and the σ into it comes out as
//! [`Paired::to_pm`](super::classes::Paired::to_pm) of this module's.
//!
//! **Each block is separable**, an external factor of f_ia (`F`, the
//! correlated core's `c × v` block of [`Inputs::fock`]) times an active one
//! of the RDMs, the derivation's. The active factor goes into the two
//! classes' bases once a call, `M̃ = U_Pᵀ M U_Q` (Sir–Sijrs's a vector,
//! `w = Σ_κtu c_κ γ_tu U_κtu,k`), and the external factor is a few
//! contractions against F:
//!
//! ```text
//! Sijr ← Si     σ[r,j,i,k] += Σ_m M̃[k,m] (2 F[j,r] y[i,m] − F[i,r] y[j,m])
//! Srsi ← Sr     σ[r,s,i,k] += Σ_m M̃[k,m] (2 F[i,r] y[s,m] − F[i,s] y[r,m])
//! Sijrs ← Sir   σ[i,r,j,s] += 2 F[i,r] z[s,j] − F[j,r] z[s,i] + 2 F[j,s] z[r,i] − F[i,s] z[r,j]
//! ```
//!
//! `z[a,l] = Σ_k w_k y[a,l,k]`, and each backward direction the transpose.
//! Every step is an `fb_recipes` contraction on the caller's stream:
//! nothing is launched of this module's own, and nothing read back.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes};

use super::{FockBlock, Inputs, Space};
use crate::class::{self, Class};
use crate::integrals::Counts;

/// An operand of a step: the state's, the caller's or a held
/// intermediate's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Dm1,
    Dm2,
    /// f_ia, the correlated core's rows.
    F,
    /// U of the pair's larger class, Sijr's or Srsi's.
    UBig,
    /// U of its smaller, Si's, Sr's or Sir's.
    USmall,
    /// The amplitudes read.
    Y,
    /// The σ written.
    Out,
    /// The active factor against the smaller class's U, `n × m_small`.
    R,
    /// M̃, `m_big × m_small`; Sir–Sijrs's w, `m_small`.
    M,
    /// The amplitudes contracted over one class's modes.
    Z,
}

/// One contraction: `out = alpha · a·b + beta · out`.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub(super) alpha: f64,
    pub(super) spec: &'static str,
    pub(super) a: (Op, Block),
    pub(super) b: (Op, Block),
    pub(super) beta: f64,
    pub(super) out: (Op, Block),
}

/// The pair `from → to` as its smaller class and whether σ goes to the
/// larger one, or `None` for a pair f_ia does not couple.
fn pair(from: Class, to: Class) -> Option<(Class, bool)> {
    match (from, to) {
        (Class::Si, Class::Sijr) | (Class::Sr, Class::Srsi) | (Class::Sir, Class::Sijrs) => {
            Some((from, true))
        }
        (Class::Sijr, Class::Si) | (Class::Srsi, Class::Sr) | (Class::Sijrs, Class::Sir) => {
            Some((to, false))
        }
        _ => None,
    }
}

/// `class`'s amplitudes at `m` modes: its tuples, then `m`; Sijrs's
/// tuples alone.
pub(super) fn y_block(class: Class, c: &Counts, m: usize) -> Block {
    let (nc, nv) = (c.core, c.virt);
    match class {
        Class::Si => Block::whole(&[nc, m]),
        Class::Sr => Block::whole(&[nv, m]),
        Class::Sir => Block::whole(&[nv, nc, m]),
        Class::Sijr => Block::whole(&[nv, nc, nc, m]),
        Class::Srsi => Block::whole(&[nv, nv, nc, m]),
        _ => Block::whole(&[nc, nv, nc, nv]),
    }
}

/// The modes of `class` over a U of `u_len` doubles: 1 for Sijrs, which
/// has none.
fn modes(class: Class, c: &Counts, u_len: usize) -> usize {
    let d = class::sizes(class, c).0;
    if class == Class::Sijrs {
        1
    } else {
        u_len.checked_div(d).unwrap_or(0)
    }
}

/// The amplitudes of `class` over a U of `u_len` doubles.
fn amplitudes(class: Class, c: &Counts, u_len: usize) -> usize {
    y_block(class, c, modes(class, c, u_len))
        .dims()
        .iter()
        .product()
}

/// The steps of `small`'s pair, to the larger class when `up`, at the
/// modes `(m_big, m_small)`, each operand's block.
pub(super) fn steps(
    small: Class,
    up: bool,
    space: &Space,
    (mb, ms): (usize, usize),
) -> [Option<Step>; 7] {
    let c = &space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let w = Block::whole;
    let f = (Op::F, space.block(FockBlock::CoreVirtual));
    let big = match small {
        Class::Si => Class::Sijr,
        Class::Sr => Class::Srsi,
        _ => Class::Sijrs,
    };
    let (y, out) = if up {
        (y_block(small, c, ms), y_block(big, c, mb))
    } else {
        (y_block(big, c, mb), y_block(small, c, ms))
    };
    let (y, out) = ((Op::Y, y), (Op::Out, out));
    let step = |alpha, spec, a, b, beta, out| Step {
        alpha,
        spec,
        a,
        b,
        beta,
        out,
    };
    let (dm1, dm2) = ((Op::Dm1, w(&[n, n])), (Op::Dm2, w(&[n; 4])));
    let (ub, us) = ((Op::UBig, w(&[mb, n])), (Op::USmall, w(&[ms, n, n, n])));
    let (r, m) = ((Op::R, w(&[n, ms])), (Op::M, w(&[mb, ms])));
    let n2 = n * n;
    let coupling = |k| {
        (
            Op::USmall,
            Block::of(&[ms, 2, n2], &[0, k, 0], &[ms, 1, n2]),
        )
    };
    let (made, read) = ((Op::M, w(&[ms, 1])), (Op::M, w(&[ms])));
    let (sir_dm1, sir_z) = ((Op::Dm1, w(&[n2])), (Op::Z, w(&[nv, nc])));
    let (si_z, sr_z) = ((Op::Z, w(&[nc, mb])), (Op::Z, w(&[nv, mb])));
    match (small, up) {
        (Class::Si, true) => pad([
            step(2.0, "pr,mpxr->xm", dm1, us, 0.0, r),
            step(-1.0, "qxpr,mpqr->xm", dm2, us, 1.0, r),
            step(1.0, "kx,xm->km", ub, r, 0.0, m),
            step(1.0, "km,im->ik", m, y, 0.0, si_z),
            step(2.0, "jr,ik->rjik", f, si_z, 1.0, out),
            step(-1.0, "ir,jk->rjik", f, si_z, 1.0, out),
        ]),
        (Class::Si, false) => pad([
            step(2.0, "pr,mpxr->xm", dm1, us, 0.0, r),
            step(-1.0, "qxpr,mpqr->xm", dm2, us, 1.0, r),
            step(1.0, "kx,xm->km", ub, r, 0.0, m),
            step(2.0, "jr,rjik->ik", f, y, 0.0, si_z),
            step(-1.0, "jr,rijk->ik", f, y, 1.0, si_z),
            step(1.0, "km,ik->im", m, si_z, 1.0, out),
        ]),
        (Class::Sr, true) => pad([
            step(1.0, "xqpr,mpqr->xm", dm2, us, 0.0, r),
            step(1.0, "kx,xm->km", ub, r, 0.0, m),
            step(1.0, "km,am->ak", m, y, 0.0, sr_z),
            step(2.0, "ir,sk->rsik", f, sr_z, 1.0, out),
            step(-1.0, "is,rk->rsik", f, sr_z, 1.0, out),
        ]),
        (Class::Sr, false) => pad([
            step(1.0, "xqpr,mpqr->xm", dm2, us, 0.0, r),
            step(1.0, "kx,xm->km", ub, r, 0.0, m),
            step(2.0, "ir,raik->ak", f, y, 0.0, sr_z),
            step(-1.0, "is,asik->ak", f, y, 1.0, sr_z),
            step(1.0, "km,ak->am", m, sr_z, 1.0, out),
        ]),
        (_, true) => pad([
            step(2.0, "mcx,x->mc", coupling(0), sir_dm1, 0.0, made),
            step(-1.0, "mcx,x->mc", coupling(1), sir_dm1, 1.0, made),
            step(1.0, "alm,m->al", y, read, 0.0, sir_z),
            step(2.0, "ir,sj->irjs", f, sir_z, 1.0, out),
            step(-1.0, "jr,si->irjs", f, sir_z, 1.0, out),
            step(2.0, "js,ri->irjs", f, sir_z, 1.0, out),
            step(-1.0, "is,rj->irjs", f, sir_z, 1.0, out),
        ]),
        (_, false) => pad([
            step(2.0, "mcx,x->mc", coupling(0), sir_dm1, 0.0, made),
            step(-1.0, "mcx,x->mc", coupling(1), sir_dm1, 1.0, made),
            step(2.0, "ir,irla->al", f, y, 0.0, sir_z),
            step(-1.0, "jr,lrja->al", f, y, 1.0, sir_z),
            step(2.0, "js,lajs->al", f, y, 1.0, sir_z),
            step(-1.0, "is,ials->al", f, y, 1.0, sir_z),
            step(1.0, "al,m->alm", sir_z, read, 1.0, out),
        ]),
    }
}

/// `steps` padded to the longest pair's seven.
fn pad<const N: usize>(steps: [Step; N]) -> [Option<Step>; 7] {
    let mut all = [None; 7];
    for (to, step) in all.iter_mut().zip(steps) {
        *to = Some(step);
    }
    all
}

/// The held intermediates R, M and Z, in that order, each its doubles at
/// the modes `(m_big, m_small)`: each step reads only those before the
/// one it writes.
pub(super) fn held(small: Class, c: &Counts, (mb, ms): (usize, usize)) -> [usize; 3] {
    match small {
        Class::Si => [c.act * ms, mb * ms, c.core * mb],
        Class::Sr => [c.act * ms, mb * ms, c.virt * mb],
        _ => [0, ms, c.virt * c.core],
    }
}

/// Where `op`, a held intermediate, lies in the scratch: its offset and
/// its doubles.
pub(super) fn place(op: Op, held: &[usize; 3]) -> (usize, usize) {
    match op {
        Op::R => (0, held[0]),
        Op::M => (held[0], held[1]),
        _ => (held[0] + held[1], held[2]),
    }
}

/// The doubles of scratch [`sigma`] takes for `from → to` at its largest,
/// every class at as many modes as its basis: the held intermediates and
/// the widest contraction's. 0 for a pair with no function.
///
/// ```
/// use fb_mrpt::caspt2::Space;
/// use fb_mrpt::caspt2::sigma_ia::sigma_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Class;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 1 };
/// let up = sigma_scratch(&space, Class::Si, Class::Sijr).unwrap();
/// assert_eq!(up, sigma_scratch(&space, Class::Sijr, Class::Si).unwrap().max(up));
/// assert!(sigma_scratch(&space, Class::Si, Class::Sij).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for a pair f_ia does not couple, or a contraction past
/// the BLAS's 32-bit dispatch.
pub fn sigma_scratch(space: &Space, from: Class, to: Class) -> Result<usize> {
    let (small, up) = refuse(from, to)?;
    let c = &space.counts;
    let d = |class| class::sizes(class, c).0;
    if d(small) == 0 {
        return Ok(0);
    }
    let big = if small == Class::Sir {
        1
    } else {
        d(if small == Class::Si {
            Class::Sijr
        } else {
            Class::Srsi
        })
    };
    let modes = (big, d(small));
    let steps = steps(small, up, space, modes);
    let specs = steps
        .iter()
        .flatten()
        .map(|s| (s.spec, &s.a.1, &s.b.1, &s.out.1));
    let work = most_bytes(specs)? / size_of::<f64>();
    Ok(held(small, c, modes).iter().sum::<usize>() + work)
}

/// The pair `from → to`, or the refusal naming it.
pub(super) fn refuse(from: Class, to: Class) -> Result<(Class, bool)> {
    pair(from, to).ok_or_else(|| {
        Error::config(format!(
            "caspt2 σ: f_ia couples Si–Sijr, Sr–Srsi and Sir–Sijrs, not {from:?} → {to:?}"
        ))
    })
}

/// Adds the coupling through f_ia of the pair's H0 block C, `C^(to, from)
/// y_from`, onto `σ_to` for the state `inputs` (the module's), on `gpu`'s
/// stream.
///
/// `from` is a class, its U (`d × m` column-major, none for Sijrs) and its
/// amplitudes, `to` a class, its U and its σ, each in the module's layout,
/// over `scratch` ([`sigma_scratch`]'s doubles, or the same at the modes
/// the two U hold). Enqueue-only; a class with no function or no mode adds
/// nothing.
///
/// # Errors
/// `InvalidConfig` for a pair f_ia does not couple or `scratch` under
/// what the contractions take, before anything is enqueued for it; a
/// permute's or a gemm's failure.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4),
    "dm1 is n_act², dm2 n_act⁴"
)]
#[debug_requires(
    eq!(from.2.len(), amplitudes(from.0, &inputs.space.counts, from.1.len()))
        && eq!(to.2.len(), amplitudes(to.0, &inputs.space.counts, to.1.len())),
    "each class's amplitudes are its tuples times its U's modes"
)]
#[track_caller]
pub fn sigma(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    from: (Class, &impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    to: (Class, &impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (small, up) = refuse(from.0, to.0)?;
    let c = &inputs.space.counts;
    let (m_from, m_to) = (modes(from.0, c, from.1.len()), modes(to.0, c, to.1.len()));
    let none = |len: usize| len == 0;
    if none(from.2.len()) || none(to.2.len()) || none(m_from) || none(m_to) {
        return Ok(());
    }
    let (ub, us) = if up {
        (part(to.1, 0, to.1.len()), part(from.1, 0, from.1.len()))
    } else {
        (part(from.1, 0, from.1.len()), part(to.1, 0, to.1.len()))
    };
    let modes = if up { (m_to, m_from) } else { (m_from, m_to) };
    let held = held(small, c, modes);
    let (mut inter, mut work) = split_at_mut(scratch, held.iter().sum());
    let y = part(from.2, 0, from.2.len());
    let state = |op| match op {
        Op::Dm1 => Some(inputs.dm1),
        Op::Dm2 => Some(inputs.dm2),
        Op::F => Some(inputs.fock),
        Op::UBig => Some(ub),
        Op::USmall => Some(us),
        Op::Y => Some(y),
        _ => None,
    };
    for s in steps(small, up, &inputs.space, modes).into_iter().flatten() {
        // Held intermediates are read only below the one written.
        let (cut, len) = match s.out.0 {
            Op::Out => (held.iter().sum(), 0),
            op => place(op, &held),
        };
        let (head, mut rest) = split_at_mut(&mut inter, cut);
        let read = |(op, block): (Op, Block)| {
            let (at, len) = place(op, &held);
            let slice = state(op).unwrap_or_else(|| part(&head, at, len));
            (slice, block)
        };
        let (a, b) = (read(s.a), read(s.b));
        if s.out.0 == Op::Out {
            contract(
                gpu,
                s.alpha,
                s.spec,
                (&a.0, &a.1),
                (&b.0, &b.1),
                s.beta,
                (&mut *to.2, &s.out.1),
                &mut work,
            )?;
        } else {
            contract(
                gpu,
                s.alpha,
                s.spec,
                (&a.0, &a.1),
                (&b.0, &b.1),
                s.beta,
                (&mut part_mut(&mut rest, 0, len), &s.out.1),
                &mut work,
            )?;
        }
    }
    Ok(())
}
