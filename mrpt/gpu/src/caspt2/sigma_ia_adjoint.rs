//! Runs the couplings through f_ia backwards, bilinear in two amplitude
//! sets.
//!
//! It is the adjoint of [`super::sigma_ia`]'s [`sigma`](super::sigma_ia::sigma)
//! onto the Fock and the RDMs ([`sigma_adjoint`] over
//! [`sigma_adjoint_scratch`]'s doubles), over its three pairs, Si–Sijr,
//! Sr–Srsi and Sir–Sijrs. The sides, the bars and their conventions are
//! [`super::sigma_it_adjoint`]'s.
//!
//! # The form
//!
//! For a pair (P, Q), P the class with the core–virtual pair more (Sijr,
//! Srsi, Sijrs), the scalar differentiated is
//!
//! ```text
//! Q(L, T) = L_P · σ_P(T_Q) + L_Q · σ_Q(T_P) = L_P · C T_Q + T_P · C L_Q
//! ```
//!
//! σ the forward's, both ways, with no factor of this module's; U and the
//! amplitudes are held fixed. Q(L, T) = Q(T, L), and at `L = T`, one array
//! passed as both, it is `2 T_P · σ_P(T_Q)`.
//!
//! **Amplitudes** are the forward's ([`super::sigma_ia`]), one a tuple
//! and mode. A paired class's ± coordinates z go through T first
//! ([`Paired::to_tuples`](super::classes::Paired::to_tuples)), as they do
//! for the forward, and nothing comes back through Tᵀ: every P here is
//! paired, no Q is. Sijrs has no U and one mode, its [`Side::u`] unread.
//!
//! # The reverse
//!
//! Over `(y_P, y_Q)` in `(L_P, T_Q)` and `(T_P, L_Q)`, F the correlated
//! core's `c × v` block of f and M̃ the forward's active factor in the two
//! bases, Si–Sijr's bars are
//!
//! ```text
//! Z[i,k]  = Σ_m M̃[k,m] y_Q[i,m]
//! Z̄[i,k]  = Σ_jr F[j,r] (2 y_P[r,j,i,k] − y_P[r,i,j,k])
//! F̄[j,r] += Σ_ik (2 y_P[r,j,i,k] − y_P[r,i,j,k]) Z[i,k]
//! M̄[k,m] += Σ_i Z̄[i,k] y_Q[i,m]
//! R̄[x,m]  = Σ_k U_P[x,k] M̄[k,m]
//! dm1‾[p,r]     += 2 Σ_xm U_Q[pxr,m] R̄[x,m]
//! dm2‾[q,x,p,r] −= Σ_m U_Q[pqr,m] R̄[x,m]
//! ```
//!
//! and the other two pairs' their own tables' the same way. None of it is
//! written out here: a contraction's letters are each in two of its three
//! terms, so `out += α a·b` runs backwards as `ā += α out‾·b` and
//! `b̄ += α out‾·a`, contractions again, and the forward's steps are run
//! so in reverse.
//!
//! **The Fock's bar** is the rectangular `F̄[i, a] = ∂Q/∂f_ia`, whole, at
//! the entries [`FockBlock::CoreVirtual`](super::FockBlock::CoreVirtual)
//! names, the frozen core's rows and `(a, i)` untouched: the symmetric bar
//! is `½ (F̄ + F̄ᵀ)`, the caller's once over every contribution. The RDMs'
//! are at the index order the forward reads, no symmetry imposed: Si–Sijr
//! writes dm1's and dm2's, Sr–Srsi dm2's, Sir–Sijrs dm1's, and none dm3's.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes};

use super::sigma_ia::{Op, Step, held, place, refuse, steps, y_block};
use super::sigma_it::{basis, on_zero};
use super::sigma_it_adjoint::{Bars, Side};
use super::{Inputs, Space};
use crate::class::Class;
use crate::integrals::Counts;
use crate::nevpt2::pc_adjoint::swapped;
use crate::nevpt2::sc_adjoint::whole_mut;

/// An operand of the forward, or its bar.
#[derive(Clone, Copy)]
enum At {
    Value(Op),
    Bar(Op),
}

/// One contraction of the reverse: `out = alpha · a·b + beta · out`.
struct Move {
    alpha: f64,
    spec: String,
    a: (At, Block),
    b: (At, Block),
    beta: f64,
    out: (At, Block),
}

impl Move {
    /// The forward's `step` as it is.
    fn forward(step: &Step) -> Self {
        let value = |(op, block): (Op, Block)| (At::Value(op), block);
        Self {
            alpha: step.alpha,
            spec: step.spec.to_owned(),
            a: value(step.a),
            b: value(step.b),
            beta: step.beta,
            out: value(step.out),
        }
    }

    /// `step` backwards: its output's bar onto that of each operand that
    /// is not held fixed.
    fn backward(step: &Step) -> Result<Vec<Self>> {
        let operands = [step.a, step.b];
        (0..2)
            .filter(|&k| !matches!(operands[k].0, Op::UBig | Op::USmall | Op::Y))
            .map(|k| {
                let (onto, with) = (operands[k], operands[1 - k]);
                Ok(Self {
                    alpha: step.alpha,
                    spec: swapped(step.spec, k)?,
                    a: (At::Bar(step.out.0), step.out.1),
                    b: (At::Value(with.0), with.1),
                    beta: 1.0,
                    out: (At::Bar(onto.0), onto.1),
                })
            })
            .collect()
    }

    /// `steps` backwards, the last first.
    fn reversed(steps: &[Step]) -> Result<Vec<Self>> {
        let each: Result<Vec<_>> = steps.iter().rev().map(Self::backward).collect();
        Ok(each?.into_iter().flatten().collect())
    }
}

/// A pair's reverse, in the order it runs.
struct Plan {
    /// M̃ from the RDMs.
    build: Vec<Move>,
    /// Each `(y_P, y_Q)`'s: Z, then its bar's, F̄ and M̄.
    set: Vec<Move>,
    /// M̄ back onto the RDMs.
    back: Vec<Move>,
}

impl Plan {
    /// The reverse of `small`'s pair at the modes `[P's, Q's]`.
    fn new(small: Class, space: &Space, [mp, mq]: [usize; 2]) -> Result<Self> {
        let steps: Vec<Step> = steps(small, true, space, (mp, mq))
            .into_iter()
            .flatten()
            .collect();
        let active = |s: &&Step| matches!(s.out.0, Op::R | Op::M);
        let (rdms, sets) = steps.split_at(steps.iter().take_while(active).count());
        // σ itself is not needed: its bar is y_P.
        let z = sets.iter().filter(|s| s.out.0 != Op::Out);
        let mut set: Vec<Move> = z.map(Move::forward).collect();
        set.extend(Move::reversed(sets)?);
        Ok(Self {
            build: rdms.iter().map(Move::forward).collect(),
            set,
            back: Move::reversed(rdms)?,
        })
    }
}

/// The class with the core–virtual pair more of `small`'s pair.
fn larger(small: Class) -> Class {
    match small {
        Class::Si => Class::Sijr,
        Class::Sr => Class::Srsi,
        _ => Class::Sijrs,
    }
}

/// The doubles of `side`'s L and of its T.
fn amplitudes(side: &Side<'_>, c: &Counts) -> usize {
    y_block(side.class, c, side.kept).dims().iter().product()
}

/// Returns the doubles of scratch [`sigma_adjoint`] takes for the pair of
/// `first` and `second`, either first, over `space`, at every mode kept.
///
/// They are the forward's intermediates and their bars, and the widest
/// contraction's; 0 for a pair with no function.
///
/// ```
/// use fb_mrpt::caspt2::Space;
/// use fb_mrpt::caspt2::sigma_ia_adjoint::sigma_adjoint_scratch;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 1 };
/// let doubles = sigma_adjoint_scratch(Class::Si, Class::Sijr, &space).unwrap();
/// assert_eq!(doubles, sigma_adjoint_scratch(Class::Sijr, Class::Si, &space).unwrap());
/// assert!(sigma_adjoint_scratch(Class::Si, Class::Sij, &space).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_ia does not couple, or
/// for a contraction past the BLAS's 32-bit dispatch.
pub fn sigma_adjoint_scratch(first: Class, second: Class, space: &Space) -> Result<usize> {
    let (small, _) = refuse(first, second)?;
    let c = &space.counts;
    if c.act == 0 {
        return Ok(0);
    }
    let modes = [larger(small), small].map(|class| basis(class, c.act));
    let Plan { build, set, back } = Plan::new(small, space, modes)?;
    let moves = build.iter().chain(&set).chain(&back);
    let work = most_bytes(moves.map(|m| (m.spec.as_str(), &m.a.1, &m.b.1, &m.out.1)))?;
    let held: usize = held(small, c, modes.into()).iter().sum();
    Ok(2 * held + work.div_ceil(size_of::<f64>()))
}

/// Adds the bars of `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` onto `bars` for the
/// state `inputs` (the module's equations).
///
/// `sides` are the pair's two classes, either first; `scratch` holds
/// [`sigma_adjoint_scratch`]'s doubles. Enqueue-only; a class with no
/// function or no mode adds nothing.
///
/// ```no_run
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_mrpt::caspt2::Inputs;
/// # use fb_mrpt::caspt2::sigma_ia_adjoint::sigma_adjoint;
/// # use fb_mrpt::caspt2::sigma_it_adjoint::{Bars, Side};
/// # use fb_mrpt::class::Class;
/// # fn go(gpu: &GpuResources, inputs: &Inputs<'_>, u: [Part<'_, f64>; 2], kept: [usize; 2],
/// #       lambda: [Part<'_, f64>; 2], y: [Part<'_, f64>; 2], bars: &mut Bars<'_>,
/// #       mut work: PartMut<'_, f64>) {
/// // λ · C y over Sijr and Si, both ways: λ the one set, y the other.
/// let side = |k: usize, class| Side { class, u: u[k], kept: kept[k], left: lambda[k], right: y[k] };
/// let sides = [&side(0, Class::Sijr), &side(1, Class::Si)];
/// sigma_adjoint(gpu, inputs, sides, bars, &mut work).unwrap();
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_ia does not couple, or
/// for `scratch` under [`sigma_adjoint_scratch`]'s, before anything is
/// enqueued; a zero's, a permute's or a gemm's failure.
#[debug_requires(
    sides.iter().all(|s| {
        let d = basis(s.class, inputs.space.counts.act);
        s.kept <= d && (s.class == Class::Sijrs || s.u.len() == d * s.kept)
    }),
    "each class keeps at most its basis, its U over the modes it keeps"
)]
#[debug_requires(
    sides.iter().all(|s| {
        let len = amplitudes(s, &inputs.space.counts);
        s.left.len() == len && s.right.len() == len
    }),
    "L and T are each class's tuples times its modes"
)]
#[debug_requires(
    eq!(bars.fock.len(), inputs.space.n_mo().pow(2))
        && eq!(bars.dm1.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm2.len(), inputs.space.counts.act.pow(4)),
    "each bar written is its input's length"
)]
#[track_caller]
pub fn sigma_adjoint(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    sides: [&Side<'_>; 2],
    bars: &mut Bars<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let [first, second] = sides;
    let (small, up) = refuse(first.class, second.class)?;
    let (p, q) = if up { (second, first) } else { (first, second) };
    let c = &inputs.space.counts;
    let need = sigma_adjoint_scratch(p.class, q.class, &inputs.space)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 sigma_ia_adjoint {:?}–{:?}: its scratch is {} doubles, under the {need} it takes",
            p.class,
            q.class,
            scratch.len()
        )));
    }
    if amplitudes(p, c) * amplitudes(q, c) == 0 {
        return Ok(());
    }
    let run = Reverse {
        gpu,
        inputs,
        u: [p.u, q.u],
        held: held(small, c, (p.kept, q.kept)),
    };
    let Plan { build, set, back } = Plan::new(small, &inputs.space, [p.kept, q.kept])?;
    let values: usize = run.held.iter().sum();
    let (mut inter, mut work) = split_at_mut(scratch, 2 * values);
    on_zero(gpu, &mut part_mut(&mut inter, values, values))?;
    let sets = [[p.left, q.right], [p.right, q.left]];
    for m in &build {
        run.contract(m, sets[0], &mut inter, bars, &mut work)?;
    }
    for y in sets {
        let (at, len) = run.place(At::Bar(Op::Z));
        on_zero(gpu, &mut part_mut(&mut inter, at, len))?;
        for m in &set {
            run.contract(m, y, &mut inter, bars, &mut work)?;
        }
    }
    for m in &back {
        run.contract(m, sets[0], &mut inter, bars, &mut work)?;
    }
    Ok(())
}

/// A pair's reverse at a state: what its contractions read, and where its
/// intermediates lie.
struct Reverse<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    /// U of P and of Q.
    u: [Part<'a, f64>; 2],
    /// The doubles of R, M and Z.
    held: [usize; 3],
}

impl Reverse<'_, '_> {
    /// Where a held intermediate or its bar lies, its offset and doubles:
    /// R, M, Z, Z̄, M̄, R̄, the order they are written in, so each
    /// contraction reads only what lies before the one it writes.
    fn place(&self, at: At) -> (usize, usize) {
        match at {
            At::Value(op) => place(op, &self.held),
            At::Bar(op) => {
                let (offset, len) = place(op, &self.held);
                (2 * self.held.iter().sum::<usize>() - offset - len, len)
            }
        }
    }

    /// `m` over the intermediates `inter` and the set `y`, `[y_P, y_Q]`.
    #[track_caller]
    fn contract(
        &self,
        m: &Move,
        y: [Part<'_, f64>; 2],
        inter: &mut PartMut<'_, f64>,
        bars: &mut Bars<'_>,
        work: &mut PartMut<'_, f64>,
    ) -> Status {
        let onto = match m.out.0 {
            At::Bar(Op::F) => Some(&mut bars.fock),
            At::Bar(Op::Dm1) => Some(&mut bars.dm1),
            At::Bar(Op::Dm2) => Some(&mut bars.dm2),
            _ => None,
        };
        let (cut, len) = if onto.is_some() {
            (inter.len(), 0)
        } else {
            self.place(m.out.0)
        };
        let (head, mut rest) = split_at_mut(inter, cut);
        let read = |at| match at {
            At::Value(Op::Dm1) => self.inputs.dm1,
            At::Value(Op::Dm2) => self.inputs.dm2,
            At::Value(Op::F) => self.inputs.fock,
            At::Value(Op::UBig) => self.u[0],
            At::Value(Op::USmall) => self.u[1],
            At::Value(Op::Y) => y[1],
            At::Bar(Op::Out) => y[0],
            at => {
                let (offset, len) = self.place(at);
                part(&head, offset, len)
            }
        };
        let mut out = match onto {
            Some(bar) => whole_mut(bar),
            None => part_mut(&mut rest, 0, len),
        };
        contract(
            self.gpu,
            m.alpha,
            &m.spec,
            (&read(m.a.0), &m.a.1),
            (&read(m.b.0), &m.b.1),
            m.beta,
            (&mut out, &m.out.1),
            work,
        )
    }
}
