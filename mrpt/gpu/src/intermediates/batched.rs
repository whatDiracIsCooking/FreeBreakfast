//! Contracts a slab class's norm or H table over its one batch index: a
//! contraction and a batched dot.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, OP_N, Part, part, split_at_mut};

use super::{einsum, einsum_scratch, terms};

/// `out[t] += alpha Σ_{u,v} X[t,u] M[u,v] Y[t,v]` for a three-operand
/// string (`"rpji,raji,pa->rji"`), or `out[t] += alpha Σ_v X[t,v] Y[t,v]`
/// for a two-operand one (`"ri,ri->ir"`): a slab class's norm or H table.
/// The operands come in the string's order, each its slice and extents.
/// M is the one missing an output letter, X the first of the others and Y
/// the second; the output's letters `t` are in X and in Y, and `v` are Y's
/// others but a letter Y names twice, which is a trace of Y alone
/// (`"rpqi,raai,qp->ir"`). `Z = X M` (or X alone) by `einsum`
/// (`"X,M->tv"`), Y laid out `tv` by `einsum` too unless it lies so (a
/// trace through `delta`, the identity), then one strided-batched gemm of
/// `1 × 1` products over `t`, each Z's row of `t` against Y's. Every
/// tensor dense row-major, `out` in `t`'s order; `scratch` holds
/// `quadratic_scratch`'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a string of another
/// shape, extents past the BLAS's 32-bit dispatch, or `scratch` under its
/// need; the einsum's or the gemm's failure.
#[track_caller]
pub(crate) fn quadratic(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    delta: Part<'_, f64>,
    alpha: f64,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let plan = Quadratic::new(spec, &dims)?;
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
    let [x, y] = plan.xy.map(|k| operands[k]);
    let (mut z, mut rest) = split_at_mut(scratch, t * v);
    let (mut laid, mut work) = split_at_mut(&mut rest, if plan.permute_y { t * v } else { 0 });
    gpu.stream().zero(&mut z)?;
    let pair = [x, plan.m.map_or(x, |k| operands[k])];
    let xm = &pair[..=usize::from(plan.m.is_some())];
    einsum(gpu, &plan.xm, xm, None, 1.0, (&mut z, &plan.tv), &mut work)?;
    if plan.permute_y {
        gpu.stream().zero(&mut laid)?;
        einsum(
            gpu,
            &plan.yy,
            &[y],
            Some(delta),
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

/// The doubles of scratch `quadratic` takes for `spec` over operands of
/// these extents, in the string's order.
///
/// # Errors
/// `InvalidConfig` for a string `quadratic` refuses.
pub(crate) fn quadratic_scratch(spec: &str, dims: &[&[usize]]) -> Result<usize> {
    Quadratic::new(spec, dims).map(|q| q.need)
}

/// `quadratic`'s plan.
struct Quadratic {
    /// X's and Y's places among the operands, and M's.
    xy: [usize; 2],
    m: Option<usize>,
    /// `"X,M->tv"` (or `"X->tv"`) and `"Y->tv"`.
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
    fn new(spec: &str, dims: &[&[usize]]) -> Result<Self> {
        let fail = |why: &str| Error::config(format!("nevpt2 {spec}: {why}"));
        let (ins, t) = terms(spec)?;
        if ins.len() != dims.len() || ins.iter().zip(dims).any(|(l, d)| l.len() != d.len()) {
            return Err(fail("its terms are not its operands' ranks"));
        }
        let full = |l: &Vec<u8>| t.iter().all(|c| l.contains(c));
        let (xy, m) = match ins.len() {
            2 if full(&ins[0]) && full(&ins[1]) => ([0, 1], None),
            3 => {
                let m = (0..3)
                    .find(|&k| !full(&ins[k]))
                    .ok_or_else(|| fail("no operand is M"))?;
                let mut xy = (0..3).filter(|&k| k != m);
                let pair = [xy.next().unwrap_or(0), xy.next().unwrap_or(0)];
                if !pair.iter().all(|&k| full(&ins[k])) {
                    return Err(fail("an output letter is not in X and Y"));
                }
                (pair, Some(m))
            }
            _ => return Err(fail("not two or three operands")),
        };
        let (xl, yl) = (&ins[xy[0]], &ins[xy[1]]);
        let twice = |c: &u8| yl.iter().filter(|&x| x == c).count() > 1;
        let v: Vec<u8> = yl
            .iter()
            .copied()
            .filter(|c| !t.contains(c) && !twice(c))
            .collect();
        let ext = |c: u8| -> usize {
            ins.iter()
                .zip(dims)
                .find_map(|(l, d)| l.iter().position(|&x| x == c).map(|k| d[k]))
                .unwrap_or(1)
        };
        let tv_letters: Vec<u8> = t.iter().chain(&v).copied().collect();
        let tv_dims: Vec<usize> = tv_letters.iter().map(|&c| ext(c)).collect();
        let nt: usize = t.iter().map(|&c| ext(c)).product();
        let nv: usize = v.iter().map(|&c| ext(c)).product();
        let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
        let tv = s(&tv_letters);
        let xm = match m {
            Some(k) => format!("{},{}->{tv}", s(xl), s(&ins[k])),
            None => format!("{}->{tv}", s(xl)),
        };
        let yy = format!("{}->{tv}", s(yl));
        let permute_y = *yl != tv_letters;
        let x_dims = [dims[xy[0]], m.map_or(dims[xy[0]], |k| dims[k])];
        let x_dims = &x_dims[..=usize::from(m.is_some())];
        let mut work = einsum_scratch(&xm, x_dims, &tv_dims)?;
        if permute_y {
            work = work.max(einsum_scratch(&yy, &[dims[xy[1]]], &tv_dims)?);
        }
        let dispatch = (
            i32::try_from(nt).map_err(|_| fail("its batch is past the BLAS's 32-bit dispatch"))?,
            i32::try_from(nv)
                .map_err(|_| fail("its inner extent is past the BLAS's 32-bit dispatch"))?,
        );
        Ok(Self {
            xy,
            m,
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
