//! Lowers a general einsum string onto `fb_recipes::einsum`'s pairwise
//! contraction and permute, and replays a kept lowering.

use std::rc::Rc;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::{Kept, LOWERED, LOWERED_KEPT, MAX_RANK};

/// The input terms and the output term of `spec`, `"ab,bc->ac"`.
pub(crate) fn terms(spec: &str) -> Result<(Vec<Vec<u8>>, Vec<u8>)> {
    let fail = |why: &str| Error::config(format!("einsum {spec}: {why}"));
    let (ins, out) = spec.split_once("->").ok_or_else(|| fail("no `->`"))?;
    let ins: Vec<Vec<u8>> = ins.split(',').map(|t| t.bytes().collect()).collect();
    let all = ins.iter().flatten().chain(out.as_bytes());
    if ins.is_empty() || !all.clone().all(u8::is_ascii_lowercase) {
        return Err(fail("a term is not lowercase letters"));
    }
    Ok((ins, out.bytes().collect()))
}

/// Where a term's elements are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// The caller's operand.
    Op(usize),
    /// The identity a trace contracts with.
    Delta,
    /// An intermediate, `len` doubles from `at` in the scratch.
    Tmp { at: usize, len: usize },
    /// The caller's output.
    Out,
}

/// A dense row-major tensor of the lowering: where, and its letters'
/// extents in order.
#[derive(Clone, Debug)]
struct Term {
    slot: Slot,
    letters: Vec<u8>,
    dims: Vec<usize>,
}

/// The device side of a lowering; none to measure its scratch alone.
struct Device<'r, 'a> {
    gpu: &'r GpuResources,
    ops: &'r [Part<'a, f64>],
    delta: Option<Part<'a, f64>>,
    out: PartMut<'r, f64>,
    /// The intermediates, then the contractions' scratch.
    tmp: PartMut<'r, f64>,
    work: PartMut<'r, f64>,
}

/// What a lowering takes of the scratch: its intermediates' doubles, and
/// the most one contraction takes beside them.
#[derive(Clone, Copy, Debug, Default)]
struct Need {
    tmp: usize,
    work: usize,
}

/// One pairwise `contract` or `permute` of a lowering (the module's step
/// 3), kept to be replayed: the intermediate it zeroes first, its terms'
/// slots (the target last) and each term's axes (each its first letter and
/// extent), the letters looped over and their extents, the pair's string
/// (none for a permute), a permute's axes, and whether it is the last,
/// the one at the caller's scale. Its size is its letters', never its
/// extents'.
#[derive(Debug)]
struct Call {
    zero: Option<(usize, usize)>,
    slots: Vec<Slot>,
    grouped: Vec<Vec<(u8, usize)>>,
    looped: Vec<u8>,
    loop_extents: Vec<usize>,
    pair: Option<String>,
    axes: Vec<usize>,
    last: bool,
}

/// A lowering: what it takes of the scratch, and its calls in order.
#[derive(Debug)]
pub(super) struct Lowered {
    need: Need,
    calls: Vec<Call>,
}

/// `out += alpha · spec(operands)` on `gpu`'s stream: numpy's einsum over
/// dense row-major tensors, each operand its slice and its extents, the
/// output likewise, lowered onto `fb_recipes::einsum`'s pairwise
/// contraction and permute (the module's "The einsum"). `delta` is the
/// identity of the extent of any letter a trace sums. `scratch` holds
/// `einsum_scratch`'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a string the
/// lowering refuses, a trace with no `delta`, or `scratch` under its
/// need; a zero's, a permute's or a gemm's failure.
#[debug_requires(
    operands.iter().all(|(p, d)| p.len() == d.iter().product::<usize>()),
    "each operand is its extents' length"
)]
#[debug_requires(
    eq!(out.0.len(), out.1.iter().product::<usize>()),
    "the output is its extents' length"
)]
#[track_caller]
pub(crate) fn einsum(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    delta: Option<Part<'_, f64>>,
    alpha: f64,
    out: (&mut impl DeviceSliceMut<f64>, &[usize]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let lowered = lowering(spec, &dims, out.1)?;
    let need = lowered.need;
    if scratch.len() < need.tmp + need.work {
        return Err(Error::config(format!(
            "einsum {spec}: its scratch is {} doubles, under the {} it takes",
            scratch.len(),
            need.tmp + need.work
        )));
    }
    let ops: Vec<Part<'_, f64>> = operands.iter().map(|o| o.0).collect();
    let len = out.0.len();
    let (tmp, work) = split_at_mut(scratch, need.tmp);
    let mut device = Device {
        gpu,
        ops: &ops,
        delta,
        out: part_mut(out.0, 0, len),
        tmp,
        work,
    };
    replay(&lowered, alpha, &mut device)
}

/// The doubles of scratch `einsum` takes for `spec` over operands and
/// an output of these extents.
///
/// # Errors
/// `InvalidConfig` for a string the lowering refuses.
pub(crate) fn einsum_scratch(spec: &str, dims: &[&[usize]], out: &[usize]) -> Result<usize> {
    let need = lowering(spec, dims, out)?.need;
    Ok(need.tmp + need.work)
}

/// The lowering of `spec` over these extents, from [`LOWERED`] when this
/// thread lowered it before; a refusal is lowered again each time, never
/// kept.
pub(super) fn lowering(spec: &str, dims: &[&[usize]], out: &[usize]) -> Result<Rc<Lowered>> {
    let extents = || {
        dims.iter()
            .chain([&out])
            .flat_map(|d| std::iter::once(d.len()).chain(d.iter().copied()))
    };
    let kept = LOWERED.with_borrow(|kept| {
        let mut at = kept.get(spec)?.iter();
        at.find(|k| k.extents.iter().copied().eq(extents()))
            .map(|k| Rc::clone(&k.lowered))
    });
    if let Some(lowered) = kept {
        return Ok(lowered);
    }
    let lowered = Rc::new(lower(spec, dims, out)?);
    LOWERED.with_borrow_mut(|kept| {
        if kept.values().map(Vec::len).sum::<usize>() >= LOWERED_KEPT {
            kept.clear();
        }
        let entry = Kept {
            extents: extents().collect(),
            lowered: Rc::clone(&lowered),
        };
        kept.entry(spec.to_owned()).or_default().push(entry);
    });
    Ok(lowered)
}

/// `lowered`'s calls enqueued on `device` in order, the last at `alpha`
/// and the others at 1, each looped call once at every point of its
/// looped letters, its blocks formed there; each intermediate zeroed
/// before the call that writes it.
#[track_caller]
fn replay(lowered: &Lowered, alpha: f64, device: &mut Device<'_, '_>) -> Status {
    for call in &lowered.calls {
        if let Some((at, len)) = call.zero {
            let mut fresh = part_mut(&mut device.tmp, at, len);
            device.gpu.stream().zero(&mut fresh)?;
        }
        let scale = if call.last { alpha } else { 1.0 };
        let total: usize = call.loop_extents.iter().product();
        #[expect(
            clippy::disallowed_macros,
            reason = "a looped letter's index, a few a call"
        )]
        let mut at = vec![0; call.looped.len()];
        for _ in 0..total {
            let blocks: Vec<Block> = (call.grouped.iter())
                .map(|g| block_at(g, &call.looped, &at))
                .collect();
            device.step(
                &call.slots,
                &blocks,
                call.pair.as_deref(),
                &call.axes,
                scale,
            )?;
            for k in (0..at.len()).rev() {
                at[k] += 1;
                if at[k] < call.loop_extents[k] {
                    break;
                }
                at[k] = 0;
            }
        }
    }
    Ok(())
}

/// A term's block, its axes `g`, with the letters `looped` at `at`: each
/// folded into the free axis after it as an offset.
fn block_at(g: &[(u8, usize)], looped: &[u8], at: &[usize]) -> Block {
    let (mut whole, mut first, mut dims) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pending_extent, mut pending_at) = (1usize, 0usize);
    for &(c, e) in g {
        if let Some(k) = looped.iter().position(|&x| x == c) {
            pending_at = pending_at * e + at[k];
            pending_extent *= e;
        } else {
            whole.push(pending_extent * e);
            first.push(pending_at * e);
            dims.push(e);
            (pending_extent, pending_at) = (1, 0);
        }
    }
    Block::of(&whole, &first, &dims)
}

/// The operands' terms of `spec` over `dims` and its output's letters,
/// every term its rank, every letter one extent and none twice in the
/// output.
fn checked(spec: &str, dims: &[&[usize]], out_dims: &[usize]) -> Result<(Vec<Term>, Vec<u8>)> {
    let fail = |why: String| Error::config(format!("einsum {spec}: {why}"));
    let (ins, out) = terms(spec)?;
    if ins.len() != dims.len() {
        return Err(fail(format!(
            "{} terms over {} operands",
            ins.len(),
            dims.len()
        )));
    }
    let mut extent = [None::<usize>; 128];
    let mut check = |letters: &[u8], d: &[usize]| -> Status {
        if letters.len() != d.len() {
            return Err(fail(format!(
                "a term of rank {} names {}",
                d.len(),
                letters.len()
            )));
        }
        for (&c, &e) in letters.iter().zip(d) {
            if *extent[usize::from(c)].get_or_insert(e) != e {
                return Err(fail(format!("`{}` has two extents", char::from(c))));
            }
        }
        Ok(())
    };
    let mut list = Vec::new();
    for (k, (letters, d)) in ins.iter().zip(dims).enumerate() {
        check(letters, d)?;
        list.push(Term {
            slot: Slot::Op(k),
            letters: letters.clone(),
            dims: d.to_vec(),
        });
    }
    check(&out, out_dims)?;
    if out.iter().enumerate().any(|(k, c)| out[..k].contains(c)) {
        return Err(fail("a letter twice in the output".into()));
    }
    Ok((list, out))
}

/// The module's step 1: each trace of `list` a contraction with δ, over a
/// fresh capital letter, the δ terms joined after the operands.
#[expect(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
fn untrace(list: &mut Vec<Term>) {
    let mut fresh = b'A';
    let mut traces = Vec::new();
    for term in list.iter_mut() {
        for k in 0..term.letters.len() {
            let c = term.letters[k];
            if term.letters[..k].contains(&c) {
                term.letters[k] = fresh;
                traces.push(Term {
                    slot: Slot::Delta,
                    letters: vec![fresh, c],
                    dims: vec![term.dims[k]; 2],
                });
                fresh += 1;
            }
        }
    }
    list.extend(traces);
}

/// Two terms of a list to contract next: their places, the first the
/// lower, the letters their product keeps and its doubles.
struct Pair {
    i: usize,
    j: usize,
    kept: Vec<u8>,
    len: usize,
}

/// The pair of `list` whose product, over the letters `out_term` or a
/// later term reads, is the least; none where every pair shares such a
/// letter.
fn least_pair(list: &[Term], out_term: &Term) -> Option<Pair> {
    let mut best: Option<Pair> = None;
    for i in 0..list.len() {
        for j in i + 1..list.len() {
            let later = |c: &u8| {
                out_term.letters.contains(c)
                    || (0..list.len()).any(|k| k != i && k != j && list[k].letters.contains(c))
            };
            let (a, b) = (&list[i].letters, &list[j].letters);
            if a.iter().any(|c| b.contains(c) && later(c)) {
                continue;
            }
            let mut kept: Vec<u8> = Vec::new();
            for &c in a.iter().chain(b) {
                if later(&c) && !kept.contains(&c) {
                    kept.push(c);
                }
            }
            let len = kept.iter().map(|&c| extent_of(list, c)).product();
            if best.as_ref().is_none_or(|b| len < b.len) {
                best = Some(Pair { i, j, kept, len });
            }
        }
    }
    best
}

/// The lowering, its need and its calls.
#[track_caller]
fn lower(spec: &str, dims: &[&[usize]], out_dims: &[usize]) -> Result<Lowered> {
    let fail = |why: String| Error::config(format!("einsum {spec}: {why}"));
    let (mut list, out) = checked(spec, dims, out_dims)?;

    // 1. Each trace a contraction with δ, over a fresh capital letter.
    untrace(&mut list);

    // 2. Two operands at a time, the least product first.
    let mut need = Need::default();
    let mut calls = Vec::new();
    let out_term = Term {
        slot: Slot::Out,
        letters: out,
        dims: out_dims.to_vec(),
    };
    while list.len() > 2 {
        let Pair { i, j, kept, len } = least_pair(&list, &out_term)
            .ok_or_else(|| fail("every pair of operands shares a batch index".into()))?;
        let tmp = Term {
            slot: Slot::Tmp { at: need.tmp, len },
            dims: kept.iter().map(|&c| extent_of(&list, c)).collect(),
            letters: kept,
        };
        let zero = Some((need.tmp, len));
        need.tmp += len;
        let b = list.remove(j);
        let a = list.remove(i);
        let (call, work) = binary(spec, [&a, &b, &tmp])?;
        need.work = need.work.max(work);
        calls.push(Call { zero, ..call });
        list.insert(i, tmp);
    }
    let (call, work) = match list.as_slice() {
        [a] => binary(spec, [a, &out_term])?,
        [a, b] => binary(spec, [a, b, &out_term])?,
        _ => return Err(fail("no operand".into())),
    };
    need.work = need.work.max(work);
    calls.push(Call { last: true, ..call });
    Ok(Lowered { need, calls })
}

/// A letter's extent among the terms.
fn extent_of(list: &[Term], c: u8) -> usize {
    list.iter()
        .find_map(|t| t.letters.iter().position(|&x| x == c).map(|k| t.dims[k]))
        .unwrap_or(1)
}

/// The target, the last of `all`, `+=` the product of the others (one or
/// two), each letter in exactly two terms, as one [`Call`] looped over
/// as many `contract` or `permute` calls as its looped letters' points
/// (the module's step 3), its intermediate unzeroed and not the last; and
/// the doubles of scratch one contraction takes.
#[expect(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
#[track_caller]
fn binary<const N: usize>(spec: &str, all: [&Term; N]) -> Result<(Call, usize)> {
    let fail = |why: String| Error::config(format!("einsum {spec}: {why}"));
    let holders =
        |c: u8| -> Vec<usize> { (0..N).filter(|&t| all[t].letters.contains(&c)).collect() };
    for t in all {
        for &c in &t.letters {
            if holders(c).len() != 2 {
                return Err(fail(format!(
                    "`{}` is in {} terms of a pairwise step",
                    char::from(c),
                    holders(c).len()
                )));
            }
        }
    }
    // `c` is one axis with the letter before it, `x`, if it follows `x` in
    // every term holding either.
    let follows = |x: u8, c: u8| {
        holders(x) == holders(c)
            && holders(c).iter().all(|&t| {
                let l = &all[t].letters;
                l.iter()
                    .position(|&y| y == x)
                    .is_some_and(|k| l.get(k + 1) == Some(&c))
            })
    };
    // Each term as its axes, each its first letter and extent.
    let grouped: Vec<Vec<(u8, usize)>> = all
        .iter()
        .map(|t| {
            let mut axes: Vec<(u8, usize)> = Vec::new();
            for (k, &c) in t.letters.iter().enumerate() {
                match axes.last_mut() {
                    Some(g) if follows(t.letters[k - 1], c) => g.1 *= t.dims[k],
                    _ => axes.push((c, t.dims[k])),
                }
            }
            axes
        })
        .collect();
    // Loop over axes until every term is of rank six at most.
    let mut looped: Vec<u8> = Vec::new();
    let free =
        |g: &[(u8, usize)], looped: &[u8]| g.iter().filter(|(c, _)| !looped.contains(c)).count();
    while let Some(over) = grouped.iter().find(|g| free(g, &looped) > MAX_RANK) {
        let followed = |c: u8| {
            grouped
                .iter()
                .all(|g| match g.iter().position(|x| x.0 == c) {
                    None => true,
                    Some(k) => g[k + 1..].iter().any(|x| !looped.contains(&x.0)),
                })
        };
        let pick = over
            .iter()
            .map(|g| g.0)
            .find(|&c| !looped.contains(&c) && followed(c));
        looped.push(pick.ok_or_else(|| fail("a term past rank six has no axis to loop".into()))?);
    }
    let loop_extents: Vec<usize> = looped
        .iter()
        .map(|&c| {
            grouped
                .iter()
                .flatten()
                .find(|g| g.0 == c)
                .map_or(1, |g| g.1)
        })
        .collect();
    let reduced: Vec<String> = grouped
        .iter()
        .map(|g| {
            g.iter()
                .filter(|x| !looped.contains(&x.0))
                .map(|x| char::from(x.0))
                .collect()
        })
        .collect();
    let at = vec![0; looped.len()];
    let first: Vec<Block> = grouped.iter().map(|g| block_at(g, &looped, &at)).collect();
    let pair = (N == 3).then(|| format!("{},{}->{}", reduced[0], reduced[1], reduced[2]));
    let work = match &pair {
        Some(s) => contract_bytes(s, &first[0], &first[1], &first[2])? / size_of::<f64>(),
        None => 0,
    };
    // A permute's axes: the target's in the operand's order.
    let axes: Vec<usize> = reduced[N - 1]
        .chars()
        .map(|c| reduced[0].chars().position(|x| x == c).unwrap_or(0))
        .collect();
    let call = Call {
        zero: None,
        slots: all.iter().map(|t| t.slot).collect(),
        grouped,
        looped,
        loop_extents,
        pair,
        axes,
        last: false,
    };
    Ok((call, work))
}

impl Device<'_, '_> {
    /// One `contract` (two sources) or `permute` (one) over the blocks of
    /// the slots, the last the target.
    #[track_caller]
    fn step(
        &mut self,
        slots: &[Slot],
        blocks: &[Block],
        pair: Option<&str>,
        axes: &[usize],
        alpha: f64,
    ) -> Status {
        let Device {
            gpu,
            ops,
            delta,
            out,
            tmp,
            work,
        } = self;
        let n = slots.len();
        // The target is the output, or the intermediate atop the stack,
        // every source below it.
        let (low, mut target) = if let Slot::Tmp { at, .. } = slots[n - 1] {
            // A target longer than its block is written within it.
            split_at_mut(tmp, at)
        } else {
            let len = tmp.len();
            (part_mut(tmp, 0, len), part_mut(out, 0, out.len()))
        };
        let read = |slot: Slot| -> Result<Part<'_, f64>> {
            match slot {
                Slot::Op(k) => Ok(ops[k]),
                Slot::Delta => delta.ok_or_else(|| Error::config("einsum: a trace with no δ")),
                Slot::Tmp { at, len } => Ok(part(&low, at, len)),
                Slot::Out => Err(Error::config("einsum: the output read as an operand")),
            }
        };
        let to = &blocks[n - 1];
        let a = read(slots[0])?;
        match pair {
            Some(spec) => {
                let b = read(slots[1])?;
                contract(
                    gpu,
                    alpha,
                    spec,
                    (&a, &blocks[0]),
                    (&b, &blocks[1]),
                    1.0,
                    (&mut target, to),
                    work,
                )
            }
            None => permute(
                gpu,
                alpha,
                (&a, &blocks[0].permuted(axes)),
                1.0,
                (&mut target, to),
            ),
        }
    }
}
