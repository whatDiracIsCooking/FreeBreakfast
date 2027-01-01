//! Builds an intermediate from its table of rows: a state's own, a pair's
//! transition, and the transition's tangent and adjoint over a chain.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::Intermediate::{A3, A25};
use super::Op::{Built, Delta, Dm1, Dm2, Dm3, F3ac, F3ca, H1e, H2e};
use super::adjoint::{
    einsum_adjoint, einsum_adjoint_scratch, offsets, rows_adjoint_scratch, whole_mut,
};
use super::{A3_TRANSITION, Intermediate, Op, Row, einsum, terms};
use crate::inputs::{EnergyBars, EnergyInputs};

/// Builds the intermediate `which` of the state `inputs`, `n_act` its
/// active orbitals, into `out` on `gpu`'s stream.
///
/// `out` is zeroed, then each row of its table summed in by `einsum`.
/// `built` holds the intermediates it reads (the module's table), each by
/// name. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`Intermediate::scratch`]'s, or an
/// intermediate it reads missing from `built`; the zero's, a permute's or
/// a gemm's failure.
#[debug_requires(eq!(out.len(), which.len(n_act)), "out is the intermediate's length")]
#[debug_requires(
    built.iter().all(|(b, p)| p.len() == b.len(n_act)),
    "each built intermediate is its length"
)]
#[track_caller]
pub fn make(
    gpu: &GpuResources,
    which: Intermediate,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    built: &[(Intermediate, Part<'_, f64>)],
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let at = Reads { inputs, built };
    let job = Job {
        which,
        n_act,
        at,
        transition: None,
        along: None,
    };
    build(gpu, &job, out, scratch)
}

/// Builds the intermediate `which` of the pair `inputs` and `overlap` =
/// ⟨I|J⟩ into `out`, on `gpu`'s stream (the module's "A transition").
///
/// `inputs` is the pair's transition RDMs (bra I) and `n_act` its active
/// orbitals. The rows are [`make`]'s rows, a row of δ alone at `overlap`
/// times its scale and A3's first `A3_TRANSITION` (the module's "A
/// transition"). `built` holds the intermediates it reads (the module's
/// table), each of the same pair, by name. A Dyall block is then K^(I,J) =
/// ⟨I|μ† [H_act, ν]|J⟩. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`Intermediate::scratch`]'s, an
/// intermediate it reads missing from `built`, or [`Intermediate::A25`],
/// which has no transition form; the zero's, a permute's or a gemm's
/// failure.
#[debug_requires(eq!(out.len(), which.len(n_act)), "out is the intermediate's length")]
#[debug_requires(
    built.iter().all(|(b, p)| p.len() == b.len(n_act)),
    "each built intermediate is its length"
)]
#[track_caller]
pub fn make_transition(
    gpu: &GpuResources,
    which: Intermediate,
    n_act: usize,
    (inputs, overlap): (&EnergyInputs<'_>, f64),
    built: &[(Intermediate, Part<'_, f64>)],
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    if which == A25 {
        return Err(Error::config(format!(
            "A25: Si's one-body block has no transition form (overlap {overlap})"
        )));
    }
    let at = Reads { inputs, built };
    let job = Job {
        which,
        n_act,
        at,
        transition: Some(overlap),
        along: None,
    };
    build(gpu, &job, out, scratch)
}

/// The doubles of scratch [`make_transition_tangent`] and
/// [`make_transition_adjoint`] take over `chain`: the most any of its
/// intermediates' build, or the reverse of its rows over a transition,
/// takes.
///
/// # Errors
/// `InvalidConfig` for [`Intermediate::A25`] in `chain`, which has no
/// transition form; a row refused by the lowering: none of the table's
/// is.
pub fn transition_derivative_scratch(chain: &[Intermediate], n_act: usize) -> Result<usize> {
    let all = [n_act; 6];
    let (ins, out) = terms(A3_TRANSITION.0)?;
    let dims: Vec<&[usize]> = ins.iter().map(|t| &all[..t.len()]).collect();
    chain.iter().try_fold(0, |most, &which| {
        if which == A25 {
            return Err(Error::config(
                "A25: Si's one-body block has no transition form",
            ));
        }
        let mut most = most
            .max(which.scratch(n_act)?)
            .max(rows_adjoint_scratch(which, n_act)?);
        if which == A3 {
            for k in 0..dims.len() {
                let reverse = einsum_adjoint_scratch(A3_TRANSITION.0, &dims, k, &all[..out.len()]);
                most = most.max(reverse?);
            }
        }
        Ok(most)
    })
}

/// Builds the tangent of [`make_transition`] over `chain` along `along`, a
/// direction of the pair's `inputs`.
///
/// `chain` is its intermediates in the order they are built (each after
/// those it reads); `made` holds their values laid one after another,
/// [`make_transition`]'s, and `out` takes their tangents in the same
/// layout. `along`'s `h1e`, `h2e`, RDMs, f3ca and f3ac are read; ⟨I|J⟩ is
/// held, so a row of δ alone has none. Each row is multilinear in what it
/// reads, so the tangent is exact: the row once a read operand, that
/// operand along the direction. `scratch` holds
/// [`transition_derivative_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// [`transition_derivative_scratch`]'s, or `scratch` under it, as
/// `InvalidConfig`; an intermediate that reads one not before it in
/// `chain`; the zero's, a permute's or a gemm's failure.
#[debug_requires(
    eq!(made.len(), chain.iter().map(|b| b.len(n_act)).sum::<usize>()),
    "made is the chain's intermediates"
)]
#[debug_requires(eq!(out.len(), made.len()), "out is made's layout")]
#[expect(
    clippy::too_many_arguments,
    reason = "make_transition's arguments over a chain"
)]
#[track_caller]
pub fn make_transition_tangent(
    gpu: &GpuResources,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    along: &EnergyInputs<'_>,
    chain: &[Intermediate],
    made: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = transition_derivative_scratch(chain, n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "transition tangent: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let lens: Vec<usize> = chain.iter().map(|b| b.len(n_act)).collect();
    let offs = offsets(&lens);
    for (w, &which) in chain.iter().enumerate() {
        let (done, mut tail) = split_at_mut(out, offs[w]);
        let values: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&made, offs[j], lens[j])))
            .collect();
        let tangents: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&done, offs[j], lens[j])))
            .collect();
        let mut into = part_mut(&mut tail, 0, lens[w]);
        let job = Job {
            which,
            n_act,
            at: Reads {
                inputs,
                built: &values,
            },
            transition: Some(0.0),
            along: Some(Reads {
                inputs: along,
                built: &tangents,
            }),
        };
        build(gpu, &job, &mut into, scratch)?;
    }
    Ok(())
}

/// Runs the reverse of [`make_transition`] over `chain`, its intermediates
/// in the order they are built, the last first.
///
/// It runs each row of each one's table over a transition against its bar
/// in `made_bar`, onto `bars`' `h1e`, `h2e`, RDMs, f3ca and f3ac and the
/// bars of the intermediates it reads. `made` holds their values,
/// [`make_transition`]'s, and `made_bar` their bars, both laid one after
/// another; `made_bar`'s are spent. ⟨I|J⟩ takes no bar, nor a row of δ
/// alone. `scratch` holds [`transition_derivative_scratch`]'s doubles.
/// Enqueue-only.
///
/// # Errors
/// [`transition_derivative_scratch`]'s, or `scratch` under it, as
/// `InvalidConfig`; an intermediate that reads one not before it in
/// `chain`; a zero's, a permute's or a gemm's failure.
#[debug_requires(
    eq!(made.len(), chain.iter().map(|b| b.len(n_act)).sum::<usize>()),
    "made is the chain's intermediates"
)]
#[debug_requires(eq!(made_bar.len(), made.len()), "made_bar is made's layout")]
#[expect(
    clippy::too_many_arguments,
    reason = "make_transition's arguments over a chain, and the bars"
)]
#[track_caller]
pub fn make_transition_adjoint(
    gpu: &GpuResources,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    chain: &[Intermediate],
    made: Part<'_, f64>,
    made_bar: &mut impl DeviceSliceMut<f64>,
    bars: &mut EnergyBars<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = transition_derivative_scratch(chain, n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "transition adjoint: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    let n4 = n_act.pow(4);
    let lens: Vec<usize> = chain.iter().map(|b| b.len(n_act)).collect();
    let offs = offsets(&lens);
    let read = |which: Intermediate, w: usize, b: Intermediate| {
        chain[..w].iter().position(|&x| x == b).ok_or_else(|| {
            Error::config(format!(
                "intermediate {which:?}: it reads {b:?}, not built before it"
            ))
        })
    };
    for w in (0..chain.len()).rev() {
        let which = chain[w];
        let values: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&made, offs[j], lens[j])))
            .collect();
        let (mut lo, rest) = split_at_mut(made_bar, offs[w]);
        let out_bar = part(&rest, 0, lens[w]);
        // Its rows against its bar, then each slice-add's rows against its
        // fdm2's bar: the add's diagonal of the intermediate's bar, read
        // back by a trace, the add's string reversed.
        let jobs = std::iter::once(None).chain(which.slices().iter().map(Some));
        for job in jobs {
            let (mut fdm2, mut work) = split_at_mut(scratch, if job.is_some() { n4 } else { 0 });
            let (rows, bar, transition) = match job {
                None => (which.rows(), out_bar, true),
                Some(&(_, rows, add, alpha)) => {
                    gpu.stream().zero(&mut fdm2)?;
                    let (from, to) = terms(add)?;
                    let gather = format!(
                        "{}->{}",
                        String::from_utf8_lossy(&to),
                        String::from_utf8_lossy(&from.concat())
                    );
                    let src = [(out_bar, &all[..which.rank()])];
                    let into = (&mut fdm2, &all[..4]);
                    einsum(
                        gpu,
                        &gather,
                        &src,
                        Some(inputs.delta),
                        alpha,
                        into,
                        &mut work,
                    )?;
                    (rows, part(&fdm2, 0, n4), false)
                }
            };
            for (k, &row) in rows.iter().enumerate() {
                // At any overlap: a row of δ alone takes no bar.
                let (spec, ops, alpha) = if transition {
                    transition_row(which, k, row, 0.0)
                } else {
                    row
                };
                let (ins, out) = terms(spec)?;
                let operands = ops
                    .iter()
                    .zip(&ins)
                    .map(|(&op, l)| {
                        operand(which, op, inputs, &values).map(|p| (p, &all[..l.len()]))
                    })
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                for (o, &op) in ops.iter().enumerate() {
                    let mut to = match op {
                        H1e => whole_mut(&mut bars.h1e),
                        H2e => whole_mut(&mut bars.h2e),
                        Dm1 => whole_mut(&mut bars.dm1),
                        Dm2 => whole_mut(&mut bars.dm2),
                        Dm3 => whole_mut(&mut bars.dm3),
                        F3ca => whole_mut(&mut bars.f3ca),
                        F3ac => whole_mut(&mut bars.f3ac),
                        Delta => continue,
                        Built(b) => {
                            let j = read(which, w, b)?;
                            part_mut(&mut lo, offs[j], lens[j])
                        }
                    };
                    einsum_adjoint(
                        gpu,
                        spec,
                        &operands,
                        o,
                        &mut to,
                        (bar, &all[..out.len()]),
                        inputs.delta,
                        alpha,
                        &mut work,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// What a row reads: a state's or a pair's inputs, and the intermediates
/// built of them, each by name.
#[derive(Clone, Copy)]
struct Reads<'a, 'p> {
    inputs: &'a EnergyInputs<'p>,
    built: &'a [(Intermediate, Part<'p, f64>)],
}

/// One intermediate's build: which, over how many active orbitals, what
/// its rows read, a transition's overlap and the tangent's direction.
struct Job<'a, 'p> {
    which: Intermediate,
    n_act: usize,
    at: Reads<'a, 'p>,
    /// ⟨I|J⟩ over a transition, `None` for a state's own.
    transition: Option<f64>,
    /// A direction of `at`, for the tangent.
    along: Option<Reads<'a, 'p>>,
}

/// [`make`]'s body, or [`make_transition`]'s at `Some` overlap; at
/// `Some` `along`, a direction of `inputs` and of `built`, the tangent.
#[track_caller]
fn build(
    gpu: &GpuResources,
    job: &Job<'_, '_>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (which, n_act, transition) = (job.which, job.n_act, job.transition);
    let need = which.scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "intermediate {which:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    gpu.stream().zero(out)?;
    let rows = which.rows();
    let n4 = n_act.pow(4);
    for k in 0..=rows.len() {
        for &(_, slice_rows, add, alpha) in which.slices().iter().filter(|s| s.0 == k) {
            let (mut fdm2, mut work) = split_at_mut(scratch, n4);
            gpu.stream().zero(&mut fdm2)?;
            for &row in slice_rows {
                run(gpu, job, row, &mut fdm2, &mut work)?;
            }
            diagonal(gpu, add, n_act, alpha, part(&fdm2, 0, n4), out)?;
        }
        if let Some(&row) = rows.get(k) {
            let row = transition.map_or(row, |overlap| transition_row(which, k, row, overlap));
            run(gpu, job, row, out, scratch)?;
        }
    }
    Ok(())
}

/// Row `k` of `which`'s table over a transition at `overlap` (the
/// module's "A transition").
fn transition_row(which: Intermediate, k: usize, row: Row, overlap: f64) -> Row {
    match row {
        _ if which == A3 && k == 0 => A3_TRANSITION,
        (spec, ops, alpha) if ops.iter().all(|&op| op == Delta) => (spec, ops, alpha * overlap),
        _ => row,
    }
}

/// What `op` names among `inputs` and `built`.
fn operand<'p>(
    which: Intermediate,
    op: Op,
    inputs: &EnergyInputs<'p>,
    built: &[(Intermediate, Part<'p, f64>)],
) -> Result<Part<'p, f64>> {
    match op {
        H1e => Ok(inputs.h1e),
        H2e => Ok(inputs.h2e),
        Dm1 => Ok(inputs.dm1),
        Dm2 => Ok(inputs.dm2),
        Dm3 => Ok(inputs.dm3),
        F3ca => Ok(inputs.f3ca),
        F3ac => Ok(inputs.f3ac),
        Delta => Ok(inputs.delta),
        Built(b) => built
            .iter()
            .find(|(name, _)| *name == b)
            .map(|(_, p)| *p)
            .ok_or_else(|| {
                Error::config(format!("intermediate {which:?}: it reads {b:?}, not given"))
            }),
    }
}

/// One row of `which`'s table summed into `out`, the rank its string's
/// output names, by `einsum`; at `Some` `along`, its tangent: the row once
/// for each operand but δ, that operand along the direction and the others
/// at `inputs` and `built`.
#[track_caller]
fn run(
    gpu: &GpuResources,
    job: &Job<'_, '_>,
    row: Row,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (which, n_act, along) = (job.which, job.n_act, job.along);
    let Reads { inputs, built } = job.at;
    let (spec, ops, alpha) = row;
    let all = [n_act; 6];
    let (in_terms, out_term) = terms(spec)?;
    let len: usize = out_term.iter().map(|_| n_act).product();
    // The row once, or once an operand moved along the direction.
    let passes = if along.is_some() { ops.len() } else { 1 };
    for m in 0..passes {
        if along.is_some() && ops[m] == Delta {
            continue;
        }
        let operands = ops
            .iter()
            .zip(&in_terms)
            .enumerate()
            .map(|(k, (&op, t))| {
                let p = match along {
                    Some(a) if m == k => operand(which, op, a.inputs, a.built),
                    _ => operand(which, op, inputs, built),
                };
                p.map(|p| (p, &all[..t.len()]))
            })
            .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
        einsum(
            gpu,
            spec,
            &operands,
            Some(inputs.delta),
            alpha,
            (&mut part_mut(out, 0, len), &all[..out_term.len()]),
            scratch,
        )?;
    }
    Ok(())
}

/// `out += alpha · src` onto a diagonal of `out`, every axis `n_act`
/// long: `spec` names `src`'s letters, then `out`'s, which are `src`'s in
/// the same order with one more letter `d` twice (`"prab->pirabi"`). For
/// each value of `d`, one permute from `src`, whole, into the block of
/// `out` that value fixes: each run of `out`'s letters after an
/// occurrence of `d` is one axis, `d` folded into it as an offset.
#[expect(
    clippy::disallowed_macros,
    reason = "the add's bookkeeping, a few letters a term, never an array's elements"
)]
#[track_caller]
fn diagonal(
    gpu: &GpuResources,
    spec: &str,
    n_act: usize,
    alpha: f64,
    src: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let fail = || Error::config(format!("slice-add {spec}: not one letter twice"));
    let (ins, to) = terms(spec)?;
    let [from] = ins.as_slice() else {
        return Err(fail());
    };
    let d: Vec<u8> = to.iter().copied().filter(|c| !from.contains(c)).collect();
    let rest: Vec<u8> = to.iter().copied().filter(|c| from.contains(c)).collect();
    if d.len() != 2 || d[0] != d[1] || &rest != from {
        return Err(fail());
    }
    // The runs of `out`'s letters: before the first `d`, then after each.
    let mut runs = vec![0u32];
    for &c in &to {
        match runs.last_mut() {
            Some(_) if c == d[0] => runs.push(0),
            Some(r) => *r += 1,
            None => {}
        }
    }
    let n = n_act;
    let dims: Vec<usize> = runs.iter().map(|&r| n.pow(r)).collect();
    let whole: Vec<usize> = runs
        .iter()
        .enumerate()
        .map(|(k, &r)| n.pow(r + u32::from(k > 0)))
        .collect();
    let laid = Block::whole(&dims);
    for i in 0..n {
        let at: Vec<usize> = dims
            .iter()
            .enumerate()
            .map(|(k, &e)| if k > 0 { i * e } else { 0 })
            .collect();
        let target = Block::of(&whole, &at, &dims);
        permute(gpu, alpha, (&src, &laid), 1.0, (&mut *out, &target))?;
    }
    Ok(())
}
