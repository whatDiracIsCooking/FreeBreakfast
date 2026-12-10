//! The strongly contracted classes' RDM-only intermediates, the port of
//! `cpp-final:src/nevpt2/energy/energy.cpp`'s `make_*` ([`make`],
//! [`Intermediate`]), and the einsum they and the classes' slab
//! contractions are written in (`einsum`, `quadratic`).
//!
//! # The intermediates
//!
//! Each is one [`Intermediate`], built by [`make`] from the state's
//! active arrays ([`EnergyInputs`]) and the intermediates it reads, so
//! each is callable on its own. Each is a table of the C++'s einsum calls,
//! **the same subscript string, operands and scale** row by row, summed
//! into the zeroed output; a C++ `transpose(s, x, {1, 0}, out, α)` is the
//! row `"ji->ij"`. Every array is dense row-major and every axis `n_act`
//! long, so a line here is checked against the C++, and the C++ against
//! the NumPy reference, by reading the two side by side.
//!
//! | C++ | Here |
//! |---|---|
//! | `make_hdm1(dm1, delta, 1.0)` | [`Intermediate::Hdm1`] |
//! | `make_a3` | [`Intermediate::A3`] |
//! | `make_k27` | [`Intermediate::K27`] |
//! | `make_rm2`, `make_rm3` | [`Intermediate::Rm2`], [`Intermediate::Rm3`] |
//! | `make_a7`'s a7 (its rm2 and rm3 the two above) | [`Intermediate::A7`] |
//! | `make_hdm2(dm1, dm2, delta, 1.0)`'s `dm2b`, and hdm2 | [`Intermediate::Dm2b`], [`Intermediate::Hdm2`] |
//! | `make_hdm3`, `make_a9` | [`Intermediate::Hdm3`], [`Intermediate::A9`] |
//!
//! A state's own intermediates alone: the C++'s `overlap` argument, 0 for
//! a QD transition, is 1 here.
//!
//! # The einsum
//!
//! `fb_recipes::einsum::contract` is a pairwise contraction of tensors of
//! rank four at most, each index in exactly two of its three terms. The
//! C++ strings are numpy's general einsum: a third operand
//! (`"ijka,pj,ik->pa"`), a trace (`"iaji,pj->pa"`), rank six
//! (`"jn,imkl->ijklmn"`). `einsum` lowers such a string onto it:
//!
//! 1. **A trace** (a letter twice in one operand) is a contraction with the
//!    identity: its second occurrence takes a fresh letter `X`, and the
//!    operand `δ` with term `Xi` joins.
//! 2. **More than two operands** are contracted two at a time, each time
//!    the pair whose product, over the letters a later term reads, is the
//!    least, into a zeroed intermediate of the caller's scratch. No pair
//!    may share a letter a later term reads (a batch index).
//! 3. **A pairwise contraction or a permute of rank past four**: letters
//!    adjacent in the same order in every term they are in, and in the
//!    same terms, are one axis; while a term still has more than four, the
//!    first of its axes that some axis follows in every term it is in is
//!    looped over, fixed in each term as an offset into the axis after it.
//!
//! Each call is then `contract` (or `permute`, for one operand), summed
//! into the output at the call's scale. A string that needs anything else
//! is refused as `InvalidConfig`. `quadratic` is the classes' one batch
//! index: `"rpji,raji,pa->rji"`, a contraction and a batched dot.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::sc::EnergyInputs;
use crate::OP_N;

/// The rank of every block `fb_recipes::einsum` takes.
const MAX_RANK: usize = 4;

/// One of the classes' RDM-only intermediates, each `n_act^rank` doubles
/// dense row-major ([`Intermediate::rank`]); the module's table has each
/// one's C++.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intermediate {
    /// `2δ − dm1ᵀ`, Sijr's metric.
    Hdm1,
    /// Sijr's Dyall block, over [`Intermediate::Hdm1`].
    A3,
    /// Srsi's Dyall block.
    K27,
    /// Srs's metric.
    Rm2,
    /// Srs's three-index metric, over [`Intermediate::Rm2`]: rank 6.
    Rm3,
    /// Srs's Dyall block, over [`Intermediate::Rm2`] and
    /// [`Intermediate::Rm3`].
    A7,
    /// `dm2` regrouped less `δ dm1`: what [`Intermediate::Hdm2`] reads.
    Dm2b,
    /// Sij's metric, over [`Intermediate::Dm2b`].
    Hdm2,
    /// Sij's three-index metric, over [`Intermediate::Hdm2`]: rank 6.
    Hdm3,
    /// Sij's Dyall block, over [`Intermediate::Hdm2`] and
    /// [`Intermediate::Hdm3`].
    A9,
}

/// What a row of an intermediate's table reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    H1e,
    H2e,
    Dm1,
    Dm2,
    Dm3,
    Delta,
    Built(Intermediate),
}

use Intermediate::{A3, A7, A9, Dm2b, Hdm1, Hdm2, Hdm3, K27, Rm2, Rm3};
use Op::{Built, Delta, Dm1, Dm2, Dm3, H1e, H2e};

/// One row: the C++'s subscripts, its operands and its scale.
type Row = (&'static str, &'static [Op], f64);

impl Intermediate {
    /// Its rows, the C++'s calls in order.
    fn rows(self) -> &'static [Row] {
        match self {
            Hdm1 => &[("ij->ij", &[Delta], 2.0), ("ji->ij", &[Dm1], -1.0)],
            A3 => &[
                ("ia,ip->pa", &[H1e, Built(Hdm1)], 1.0),
                ("ijka,pj,ik->pa", &[H2e, Delta, Dm1], 2.0),
                ("ijka,jpik->pa", &[H2e, Dm2], -1.0),
            ],
            K27 => &[
                ("ai,pi->pa", &[H1e, Dm1], -1.0),
                ("iajk,pkij->pa", &[H2e, Dm2], -1.0),
                ("iaji,pj->pa", &[H2e, Dm1], 1.0),
            ],
            Rm2 => &[
                ("iljk->ijkl", &[Dm2], 1.0),
                ("ik,jl->ijkl", &[Dm1, Delta], -1.0),
            ],
            Rm3 => &[
                ("injmkl->ijklmn", &[Dm3], 1.0),
                ("jn,imkl->ijklmn", &[Delta, Dm2], -1.0),
                ("km,ijln->ijklmn", &[Delta, Built(Rm2)], -1.0),
                ("kn,ijml->ijklmn", &[Delta, Built(Rm2)], -1.0),
            ],
            A7 => &[
                ("bi,pqia->pqab", &[H1e, Built(Rm2)], -1.0),
                ("ai,pqbi->pqab", &[H1e, Built(Rm2)], -1.0),
                ("kbij,pqkija->pqab", &[H2e, Built(Rm3)], -1.0),
                ("kaij,pqkibj->pqab", &[H2e, Built(Rm3)], -1.0),
                ("baij,pqij->pqab", &[H2e, Built(Rm2)], -1.0),
            ],
            Dm2b => &[
                ("ikjl->ijkl", &[Dm2], 1.0),
                ("jk,il->ijkl", &[Delta, Dm1], -1.0),
            ],
            Hdm2 => &[
                ("klij->ijkl", &[Built(Dm2b)], 1.0),
                ("il,kj->ijkl", &[Delta, Dm1], 1.0),
                ("jk,li->ijkl", &[Delta, Dm1], 1.0),
                ("ik,lj->ijkl", &[Delta, Dm1], -2.0),
                ("jl,ki->ijkl", &[Delta, Dm1], -2.0),
                ("il,jk->ijkl", &[Delta, Delta], -2.0),
                ("ik,jl->ijkl", &[Delta, Delta], 4.0),
            ],
            Hdm3 => &[
                ("pb,qrac->pqrabc", &[Delta, Built(Hdm2)], -1.0),
                ("br,pqac->pqrabc", &[Delta, Built(Hdm2)], -1.0),
                ("bq,prac->pqrabc", &[Delta, Built(Hdm2)], 2.0),
                ("ap,bqcr->pqrabc", &[Delta, Dm2], 2.0),
                ("ap,cr,bq->pqrabc", &[Delta, Delta, Dm1], -4.0),
                ("cr,bqap->pqrabc", &[Delta, Dm2], 2.0),
                ("bqapcr->pqrabc", &[Dm3], -1.0),
                ("ar,pc,bq->pqrabc", &[Delta, Delta, Dm1], 2.0),
                ("ar,bqcp->pqrabc", &[Delta, Dm2], -1.0),
            ],
            A9 => &[
                ("ib,pqai->pqab", &[H1e, Built(Hdm2)], 1.0),
                ("ijib,pqaj->pqab", &[H2e, Built(Hdm2)], 2.0),
                ("ijjb,pqai->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijkb,pkqaij->pqab", &[H2e, Built(Hdm3)], -1.0),
                ("ia,pqib->pqab", &[H1e, Built(Hdm2)], 1.0),
                ("ijja,pqib->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijba,pqji->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijia,pqjb->pqab", &[H2e, Built(Hdm2)], 2.0),
                ("ijka,pqkjbi->pqab", &[H2e, Built(Hdm3)], -1.0),
            ],
        }
    }

    /// Its rank: every axis is `n_act` long.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::intermediates::Intermediate;
    ///
    /// assert_eq!(Intermediate::A3.rank(), 2);
    /// assert_eq!(Intermediate::Hdm3.rank(), 6);
    /// ```
    #[must_use]
    pub fn rank(self) -> usize {
        self.rows()[0].0.len() - self.rows()[0].0.find("->").unwrap_or(0) - 2
    }

    /// Its length in doubles, `n_act^rank`.
    #[must_use]
    pub fn len(self, n_act: usize) -> usize {
        n_act.pow(self.rank() as u32)
    }

    /// The doubles of scratch [`make`] takes for it beside its output and
    /// the intermediates it reads: the most any of its rows' `einsum`
    /// takes.
    ///
    /// # Errors
    /// A row refused by the lowering, `InvalidConfig`: none of the table's
    /// is.
    pub fn scratch(self, n_act: usize) -> Result<usize> {
        let all = [n_act; 6];
        self.rows().iter().try_fold(0, |most, &(spec, _, _)| {
            let dims: Vec<&[usize]> = terms(spec)?.0.iter().map(|t| &all[..t.len()]).collect();
            Ok(most.max(einsum_scratch(spec, &dims, &all[..self.rank()])?))
        })
    }
}

/// The intermediate `which` of the state `inputs`, `n_act` its active
/// orbitals, into `out` on `gpu`'s stream: `out` zeroed, then each row of
/// its table summed in by `einsum`. `built` holds the intermediates it
/// reads (the module's table), each by name. Enqueue-only.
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
    gpu.stream().zero(out)?;
    let all = [n_act; 6];
    for &(spec, ops, alpha) in which.rows() {
        let parts = ops.iter().map(|&op| match op {
            H1e => Ok(inputs.h1e),
            H2e => Ok(inputs.h2e),
            Dm1 => Ok(inputs.dm1),
            Dm2 => Ok(inputs.dm2),
            Dm3 => Ok(inputs.dm3),
            Delta => Ok(inputs.delta),
            Built(b) => built
                .iter()
                .find(|(name, _)| *name == b)
                .map(|(_, p)| *p)
                .ok_or_else(|| {
                    Error::config(format!("nevpt2 {which:?}: it reads {b:?}, not given"))
                }),
        });
        let (in_terms, _) = terms(spec)?;
        let operands = parts
            .zip(&in_terms)
            .map(|(p, t)| p.map(|p| (p, &all[..t.len()])))
            .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
        einsum(
            gpu,
            spec,
            &operands,
            Some(inputs.delta),
            alpha,
            (&mut *out, &all[..which.rank()]),
            &mut *scratch,
        )?;
    }
    Ok(())
}

/// The input terms and the output term of `spec`, `"ab,bc->ac"`.
fn terms(spec: &str) -> Result<(Vec<Vec<u8>>, Vec<u8>)> {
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
pub(super) fn einsum(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    delta: Option<Part<'_, f64>>,
    alpha: f64,
    out: (&mut impl DeviceSliceMut<f64>, &[usize]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let need = lower(spec, &dims, out.1, alpha, None)?;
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
    lower(spec, &dims, out.1, alpha, Some(&mut device)).map(|_| ())
}

/// The doubles of scratch `einsum` takes for `spec` over operands and
/// an output of these extents.
///
/// # Errors
/// `InvalidConfig` for a string the lowering refuses.
pub(super) fn einsum_scratch(spec: &str, dims: &[&[usize]], out: &[usize]) -> Result<usize> {
    let need = lower(spec, dims, out, 1.0, None)?;
    Ok(need.tmp + need.work)
}

/// The lowering, enqueued on `device` or, without it, measured.
#[allow(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
#[track_caller]
fn lower(
    spec: &str,
    dims: &[&[usize]],
    out_dims: &[usize],
    alpha: f64,
    mut device: Option<&mut Device<'_, '_>>,
) -> Result<Need> {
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

    // 1. Each trace a contraction with δ, over a fresh capital letter.
    let mut fresh = b'A';
    let mut traces = Vec::new();
    for term in &mut list {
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

    // 2. Two operands at a time, the least product first.
    let mut need = Need::default();
    let out_term = Term {
        slot: Slot::Out,
        letters: out,
        dims: out_dims.to_vec(),
    };
    while list.len() > 2 {
        let mut best: Option<(usize, usize, Vec<u8>, usize)> = None;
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
                let size = kept.iter().map(|&c| extent_of(&list, c)).product();
                if best.as_ref().is_none_or(|b| size < b.3) {
                    best = Some((i, j, kept, size));
                }
            }
        }
        let (i, j, kept, len) =
            best.ok_or_else(|| fail("every pair of operands shares a batch index".into()))?;
        let tmp = Term {
            slot: Slot::Tmp { at: need.tmp, len },
            dims: kept.iter().map(|&c| extent_of(&list, c)).collect(),
            letters: kept,
        };
        if let Some(dev) = device.as_deref_mut() {
            let mut fresh = part_mut(&mut dev.tmp, need.tmp, len);
            dev.gpu.stream().zero(&mut fresh)?;
        }
        need.tmp += len;
        let b = list.remove(j);
        let a = list.remove(i);
        let work = binary(spec, [&a, &b, &tmp], 1.0, device.as_deref_mut())?;
        need.work = need.work.max(work);
        list.insert(i, tmp);
    }
    let work = match list.as_slice() {
        [a] => binary(spec, [a, &out_term], alpha, device)?,
        [a, b] => binary(spec, [a, b, &out_term], alpha, device)?,
        _ => return Err(fail("no operand".into())),
    };
    need.work = need.work.max(work);
    Ok(need)
}

/// A letter's extent among the terms.
fn extent_of(list: &[Term], c: u8) -> usize {
    list.iter()
        .find_map(|t| t.letters.iter().position(|&x| x == c).map(|k| t.dims[k]))
        .unwrap_or(1)
}

/// The target, the last of `all`, `+= alpha` times the product of the
/// others (one or two), each letter in exactly two terms, as one or more
/// `contract` or `permute` calls (the module's step 3); the doubles of
/// scratch one contraction takes.
#[allow(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
#[track_caller]
fn binary<const N: usize>(
    spec: &str,
    all: [&Term; N],
    alpha: f64,
    device: Option<&mut Device<'_, '_>>,
) -> Result<usize> {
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
    // Loop over axes until every term is of rank four at most.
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
        looped.push(pick.ok_or_else(|| fail("a term past rank four has no axis to loop".into()))?);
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
    // A term's block with the looped axes at `at`: each folded into the
    // free axis after it as an offset.
    let block_at = |g: &[(u8, usize)], at: &[usize]| -> Block {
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
    };
    let blocks = |at: &[usize]| -> Vec<Block> { grouped.iter().map(|g| block_at(g, at)).collect() };
    let first = blocks(&vec![0; looped.len()]);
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
    let Some(dev) = device else {
        return Ok(work);
    };
    let total: usize = loop_extents.iter().product();
    let mut at = vec![0; looped.len()];
    for _ in 0..total {
        let bl = blocks(&at);
        dev.step(&all.map(|t| t.slot), &bl, pair.as_deref(), &axes, alpha)?;
        for k in (0..at.len()).rev() {
            at[k] += 1;
            if at[k] < loop_extents[k] {
                break;
            }
            at[k] = 0;
        }
    }
    Ok(work)
}

impl Device<'_, '_> {
    /// One `contract` (two sources) or `permute` (one) over the blocks of
    /// the slots, the last the target.
    #[track_caller]
    fn step<const N: usize>(
        &mut self,
        slots: &[Slot; N],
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
        // The target is the output, or the intermediate atop the stack,
        // every source below it.
        let (low, mut target) = match slots[N - 1] {
            // A target longer than its block is written within it.
            Slot::Tmp { at, .. } => split_at_mut(tmp, at),
            _ => {
                let len = tmp.len();
                (part_mut(tmp, 0, len), part_mut(out, 0, out.len()))
            }
        };
        let read = |slot: Slot| -> Result<Part<'_, f64>> {
            match slot {
                Slot::Op(k) => Ok(ops[k]),
                Slot::Delta => delta.ok_or_else(|| Error::config("einsum: a trace with no δ")),
                Slot::Tmp { at, len } => Ok(part(&low, at, len)),
                Slot::Out => Err(Error::config("einsum: the output read as an operand")),
            }
        };
        let to = &blocks[N - 1];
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

/// `out[t] += alpha Σ_{u,v} X[t,u] M[u,v] Y[t,v]` for the string
/// `"X,Y,M->t"`, the output's letters `t` each in X and in Y, `u` X's
/// others and `v` Y's, M's letters exactly those: a slab class's norm or H
/// table (`"rpji,raji,pa->rji"`). `Z = X M` by `einsum` (`"X,M->tv"`),
/// Y permuted to `tv` unless it lies so, then one strided-batched gemm of
/// `1 × 1` products over `t`, each Z's row of `t` against Y's. Every
/// tensor dense row-major, its slice and its extents, `out` in `t`'s
/// order; `scratch` holds `quadratic_scratch`'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a string of another
/// shape, extents past the BLAS's 32-bit dispatch, or `scratch` under its
/// need; the einsum's or the gemm's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the three operands, the scale and the scratch"
)]
#[track_caller]
pub(super) fn quadratic(
    gpu: &GpuResources,
    spec: &str,
    x: (Part<'_, f64>, &[usize]),
    y: (Part<'_, f64>, &[usize]),
    m: (Part<'_, f64>, &[usize]),
    alpha: f64,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let plan = Quadratic::new(spec, [x.1, y.1, m.1])?;
    if scratch.len() < plan.need {
        return Err(Error::config(format!(
            "nevpt2 {spec}: its scratch is {} doubles, under the {} it takes",
            scratch.len(),
            plan.need
        )));
    }
    let (t, v) = (plan.t, plan.v);
    if t == 0 || v == 0 {
        return Ok(());
    }
    let (mut z, mut rest) = split_at_mut(scratch, t * v);
    let (mut laid, mut work) = split_at_mut(&mut rest, if plan.permute_y { t * v } else { 0 });
    gpu.stream().zero(&mut z)?;
    einsum(
        gpu,
        &plan.xm,
        &[x, m],
        None,
        1.0,
        (&mut z, &plan.tv),
        &mut work,
    )?;
    if plan.permute_y {
        gpu.stream().zero(&mut laid)?;
        einsum(
            gpu,
            &plan.yy,
            &[y],
            None,
            1.0,
            (&mut laid, &plan.tv),
            &mut work,
        )?;
    }
    let yd = if plan.permute_y {
        part(&laid, 0, t * v)
    } else {
        y.0
    };
    let (bt, bv) = plan.dispatch;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        1,
        1,
        bv,
        alpha,
        &z,
        1,
        i64::from(bv),
        &yd,
        bv,
        i64::from(bv),
        1.0,
        out,
        1,
        1,
        bt,
    )
}

/// The doubles of scratch `quadratic` takes for `spec` over X, Y and M
/// of these extents.
///
/// # Errors
/// `InvalidConfig` for a string `quadratic` refuses.
pub(super) fn quadratic_scratch(spec: &str, dims: [&[usize]; 3]) -> Result<usize> {
    Quadratic::new(spec, dims).map(|q| q.need)
}

/// `quadratic`'s plan.
struct Quadratic {
    /// `"X,M->tv"` and `"Y->tv"`.
    xm: String,
    yy: String,
    /// Z's extents, `t`'s then `v`'s.
    tv: Vec<usize>,
    /// `t`'s and `v`'s elements.
    t: usize,
    v: usize,
    /// The gemm's batch and inner extent.
    dispatch: (i32, i32),
    permute_y: bool,
    /// The whole scratch.
    need: usize,
}

impl Quadratic {
    fn new(spec: &str, dims: [&[usize]; 3]) -> Result<Quadratic> {
        let fail = |why: &str| Error::config(format!("nevpt2 {spec}: {why}"));
        let (ins, t) = terms(spec)?;
        let [xl, yl, ml] = <[Vec<u8>; 3]>::try_from(ins).map_err(|_| fail("not three operands"))?;
        if !t.iter().all(|c| xl.contains(c) && yl.contains(c)) {
            return Err(fail("an output letter is not in X and Y"));
        }
        let u: Vec<u8> = xl.iter().copied().filter(|c| !t.contains(c)).collect();
        let v: Vec<u8> = yl.iter().copied().filter(|c| !t.contains(c)).collect();
        let mut uv: Vec<u8> = u.iter().chain(&v).copied().collect();
        let mut mm = ml.clone();
        uv.sort_unstable();
        mm.sort_unstable();
        if uv != mm || xl.len() != dims[0].len() || yl.len() != dims[1].len() {
            return Err(fail("M's letters are not X's and Y's others"));
        }
        let ext = |c: u8| -> usize {
            [(&xl, dims[0]), (&yl, dims[1])]
                .iter()
                .find_map(|(l, d)| l.iter().position(|&x| x == c).map(|k| d[k]))
                .unwrap_or(1)
        };
        let tv_letters: Vec<u8> = t.iter().chain(&v).copied().collect();
        let tv: Vec<u8> = tv_letters.clone();
        let tv_dims: Vec<usize> = tv.iter().map(|&c| ext(c)).collect();
        let nt: usize = t.iter().map(|&c| ext(c)).product();
        let nv: usize = v.iter().map(|&c| ext(c)).product();
        let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
        let xm = format!("{},{}->{}", s(&xl), s(&ml), s(&tv_letters));
        let yy = format!("{}->{}", s(&yl), s(&tv_letters));
        let permute_y = yl != tv_letters;
        let mut work = einsum_scratch(&xm, &[dims[0], dims[2]], &tv_dims)?;
        if permute_y {
            work = work.max(einsum_scratch(&yy, &[dims[1]], &tv_dims)?);
        }
        let dispatch = (
            i32::try_from(nt).map_err(|_| fail("its batch is past the BLAS's 32-bit dispatch"))?,
            i32::try_from(nv)
                .map_err(|_| fail("its inner extent is past the BLAS's 32-bit dispatch"))?,
        );
        Ok(Quadratic {
            xm,
            yy,
            tv: tv_dims,
            t: nt,
            v: nv,
            dispatch,
            permute_y,
            need: nt * nv * (1 + usize::from(permute_y)) + work,
        })
    }
}
