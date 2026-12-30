//! The pairwise contraction a tensor method's equations are written in,
//! spelled as numpy's einsum spells it ([`contract`]), and the scratch it
//! takes ([`contract_bytes`], and [`most_bytes`] over a list): each
//! operand laid out for one gemm by the permute, the gemm, and its product
//! added into the target in the target's order, every step on the
//! caller's guard and stream, in the caller's buffers.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::wwr_blas_operation::WWR_BLAS_OP_N;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};

use super::{Block, permute};

/// How one contraction runs: its gemm's three extents, each operand's
/// block in the order the gemm reads it, and the target's in the
/// product's order.
struct Plan {
    m: usize,
    n: usize,
    k: usize,
    /// `a` as `[M, K]` and `b` as `[K, N]`, the free indices of each in
    /// its own order and the contracted ones in `a`'s.
    a: Block,
    b: Block,
    /// The product `[M, N]`, a dense scratch, read in the target's order.
    product: Block,
    /// The target in the product's order.
    target: Block,
}

impl Plan {
    /// The contraction `spec` over operands and a target laid out as `a`,
    /// `b` and `out`.
    #[track_caller]
    fn new(spec: &str, a: &Block, b: &Block, out: &Block) -> Result<Self> {
        let fail = |why: String| Error::config(format!("contraction {spec}: {why}"));
        let (ins, to) = spec
            .split_once("->")
            .ok_or_else(|| fail("no `->`".into()))?;
        let (sa, sb) = ins
            .split_once(',')
            .ok_or_else(|| fail("not two operands".into()))?;
        let terms = [(sa, a), (sb, b), (to, out)];
        // Each letter's extent, as the terms give it; 26 a case.
        let mut extent = [None::<usize>; 128];
        for (term, block) in terms {
            if term.chars().count() != block.dims().len() {
                return Err(fail(format!(
                    "`{term}` names {} axes of a rank-{} block",
                    term.chars().count(),
                    block.dims().len()
                )));
            }
            for (k, (c, &d)) in term.chars().zip(block.dims()).enumerate() {
                if !c.is_ascii_alphabetic() || term[..k].contains(c) {
                    return Err(fail(format!("`{c}` is no letter, or is twice in `{term}`")));
                }
                let seen = extent[c as usize].get_or_insert(d);
                if *seen != d {
                    return Err(fail(format!("`{c}` is both {seen} and {d}")));
                }
            }
        }
        for c in spec.chars().filter(char::is_ascii_alphabetic) {
            let count = [sa, sb, to].iter().filter(|t| t.contains(c)).count();
            if count != 2 {
                return Err(fail(format!("`{c}` is in {count} terms, not 2")));
            }
        }
        // Free indices of a, contracted ones in a's order, free ones of b.
        let free_a: Vec<char> = sa.chars().filter(|&c| to.contains(c)).collect();
        let summed: Vec<char> = sa.chars().filter(|&c| sb.contains(c)).collect();
        let free_b: Vec<char> = sb.chars().filter(|&c| to.contains(c)).collect();
        let size = |letters: &[char]| {
            letters
                .iter()
                .try_fold(1usize, |n, &c| {
                    n.checked_mul(extent[c as usize].unwrap_or(1))
                })
                .filter(|&n| i32::try_from(n).is_ok())
                .ok_or_else(|| fail(format!("{letters:?} span past a 32-bit gemm extent")))
        };
        let (m, k, n) = (size(&free_a)?, size(&summed)?, size(&free_b)?);
        // The axes of `term` in `order`.
        let axes = |term: &str, order: &[char]| -> Vec<usize> {
            order
                .iter()
                .map(|&c| term.chars().position(|x| x == c).unwrap_or(0))
                .collect()
        };
        let mk: Vec<char> = free_a.iter().chain(&summed).copied().collect();
        let kn: Vec<char> = summed.iter().chain(&free_b).copied().collect();
        let mn: Vec<char> = free_a.iter().chain(&free_b).copied().collect();
        let product_dims: Vec<usize> = mn
            .iter()
            .map(|&c| extent[c as usize].unwrap_or(1))
            .collect();
        let to_letters: Vec<char> = to.chars().collect();
        Ok(Self {
            m,
            n,
            k,
            a: a.permuted(&axes(sa, &mk)),
            b: b.permuted(&axes(sb, &kn)),
            product: Block::whole(&product_dims)
                .permuted(&axes(&mn.iter().collect::<String>(), &to_letters)),
            target: out.permuted(&axes(to, &mn)),
        })
    }

    /// The doubles of scratch each operand and the product take: none for
    /// one that already lies as the gemm reads or writes it.
    fn scratch(&self) -> [usize; 3] {
        let laid = |block: &Block, len: usize| if block.dense() { 0 } else { len };
        [
            laid(&self.a, self.m * self.k),
            laid(&self.b, self.k * self.n),
            laid(&self.target, self.m * self.n),
        ]
    }
}

/// The bytes of scratch [`contract`] takes for the contraction `spec` over
/// operands and a target laid out as `a`, `b` and `out`: what a caller
/// declares, so its step's scratch holds it.
///
/// Each of the three takes a
/// dense copy, in doubles, unless its block already lies dense in the
/// gemm's order (`a`'s free indices then the contracted ones, the
/// contracted ones then `b`'s free indices, and the target's free indices
/// of `a` then of `b`): an operand or a target in another order, or a
/// block of a larger tensor not whole in its faster axes.
///
/// # Errors
/// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind) for a
/// spec that is not a pairwise contraction of these blocks: not
/// `"x,y->z"`, a term's letters not one a block axis, a letter twice in a
/// term, in other than two terms or of two extents, or a gemm extent past
/// `i32::MAX`.
#[track_caller]
pub fn contract_bytes(spec: &str, a: &Block, b: &Block, out: &Block) -> Result<usize> {
    let doubles = Plan::new(spec, a, b, out)?.scratch();
    // No overflow: each is at most i32::MAX squared.
    Ok(doubles.iter().sum::<usize>() * size_of::<f64>())
}

/// The most [`contract_bytes`] over `specs`, each a spec and its operands'
/// and target's blocks: the one scratch a caller that runs them in turn
/// declares. None take none.
///
/// # Errors
/// The first of `specs` [`contract_bytes`] refuses, its refusal.
#[track_caller]
pub fn most_bytes<'s>(
    specs: impl IntoIterator<Item = (&'s str, &'s Block, &'s Block, &'s Block)>,
) -> Result<usize> {
    let mut most = 0;
    // A loop, not a fold, so a refusal's origin is the caller's.
    for (spec, a, b, out) in specs {
        most = most.max(contract_bytes(spec, a, b, out)?);
    }
    Ok(most)
}

/// `out = alpha · Σ a·b + beta · out` for a pairwise contraction spelled as
/// numpy's einsum spells it, `"kcld,ilcd->ki"`, on `gpu`'s stream.
///
/// Each
/// index is in exactly two of the three terms, in `a` and `out`, in `b` and
/// `out`, or contracted over `a` and `b`; an empty output term is a
/// scalar. Each operand and the target is a [`Block`] of its slice, a
/// whole tensor or a block of a larger one, its letters naming the
/// block's axes in order.
///
/// `a` is laid out `[M, K]` and `b` `[K, N]` by the permute, into
/// `scratch`, unless already so, the product `[M, N]` is one gemm, and it
/// is added into `out` in `out`'s order by the permute, or by the gemm
/// itself when `out` is already its order; [`contract_bytes`] says which.
/// At `beta` zero `out` is written and never read. Enqueue-only.
///
/// # Errors
/// [`contract_bytes`]' refusals, and a `scratch` under its bytes, each as
/// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind) before
/// anything is enqueued; and the permute's or the gemm's failure.
#[requires(
    le!(a.1.reach(), a.0.len()) && le!(b.1.reach(), b.0.len()) && le!(out.1.reach(), out.0.len()),
    "each block lies inside its slice"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "einsum's terms, its scalars and its scratch"
)]
#[track_caller]
pub fn contract(
    gpu: &GpuResources,
    alpha: f64,
    spec: &str,
    a: (&impl DeviceSlice<f64>, &Block),
    b: (&impl DeviceSlice<f64>, &Block),
    beta: f64,
    out: (&mut impl DeviceSliceMut<f64>, &Block),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let plan = Plan::new(spec, a.1, b.1, out.1)?;
    let [len_a, len_b, len_c] = plan.scratch();
    let need = len_a + len_b + len_c;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "contraction {spec}: its scratch is {} bytes, under the {} it takes",
            scratch.len() * size_of::<f64>(),
            need * size_of::<f64>()
        )));
    }
    let (m, n, k) = (plan.m, plan.n, plan.k);
    if m * n == 0 {
        return Ok(());
    }
    let (mut scratch_a, mut rest) = split_at_mut(scratch, len_a);
    let (mut scratch_b, mut scratch_c) = split_at_mut(&mut rest, len_b);
    if len_a > 0 {
        let laid = Block::whole(plan.a.dims());
        permute(gpu, 1.0, (a.0, &plan.a), 0.0, (&mut scratch_a, &laid))?;
    }
    if len_b > 0 {
        let laid = Block::whole(plan.b.dims());
        permute(gpu, 1.0, (b.0, &plan.b), 0.0, (&mut scratch_b, &laid))?;
    }
    let op_a = if len_a > 0 {
        part(&scratch_a, 0, m * k)
    } else {
        part(a.0, plan.a.offset(), m * k)
    };
    let op_b = if len_b > 0 {
        part(&scratch_b, 0, k * n)
    } else {
        part(b.0, plan.b.offset(), k * n)
    };
    // Row-major [M, N] = [M, K] [K, N] is column-major Cᵀ = Bᵀ Aᵀ, each
    // operand as it lies.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "Plan::new refuses an extent past an i32"
    )]
    let (gm, gn, gk) = (n as i32, m as i32, k as i32);
    let (ld_b, ld_a) = (gm.max(1), gk.max(1));
    let (data, target) = out;
    if len_c > 0 {
        let mut product = part_mut(&mut scratch_c, 0, m * n);
        gpu.gemm(
            WWR_BLAS_OP_N,
            WWR_BLAS_OP_N,
            gm,
            gn,
            gk,
            1.0,
            &op_b,
            ld_b,
            &op_a,
            ld_a,
            0.0,
            &mut product,
            ld_b,
        )?;
        permute(gpu, alpha, (&product, &plan.product), beta, (data, target))
    } else {
        let mut product = part_mut(data, plan.target.offset(), m * n);
        gpu.gemm(
            WWR_BLAS_OP_N,
            WWR_BLAS_OP_N,
            gm,
            gn,
            gk,
            alpha,
            &op_b,
            ld_b,
            &op_a,
            ld_a,
            beta,
            &mut product,
            ld_b,
        )
    }
}
