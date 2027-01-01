//! Builds what every theory's PT2 transition density reads: T's weights, dm2_h(ρ) and the classes' S₁(ρ).
//!
//! ρ is one bra's T-weighted transition RDMs, dm1 and dm2, and D^PT2 has a
//! block for three classes alone, whose row reads S₁, PC's over ρ:
//!
//! | class | block | S₁(ρ) |
//! |---|---|---|
//! | Sr, over r | D[r, u] | `ρ2[r′,p,q,u]` at μ = (p, q, r′) |
//! | Si, over i | D[u, i] | `dm2_h(ρ)[r,p,q,u]`, `dm2_h[a,b,c,d] = 2 ρ1[a,b] δ_cd − ρ2[a,b,d,c]` |
//! | Sir, over (r, i) | D[r, i] | `[2 ρ1[q,p]; −ρ1[q,p]]` at μ = (x, p, q) |

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, split_at_mut};
use fb_recipes::einsum::{Block, permute};

use crate::class::{self, Class};
use crate::integrals::Counts;
use crate::intermediates::{einsum, einsum_scratch};

/// How far T may be from antisymmetric, of its largest element: the C++'s
/// `kPt2AntisymmetryTol`, and `fb_mcscf::nac`'s.
const ANTISYMMETRY: f64 = 1e-12;

/// Sr's and Si's S₁ over their two-index RDM, `S₁[(p, q, r), a]`.
const S1: &str = "rpqa->pqra";

/// A class's block of D: its rows, the batch axis, and its columns.
pub(crate) fn block(class: Class, c: &Counts) -> (usize, usize) {
    match class {
        Class::Sr => (c.virt, c.act),
        Class::Si => (c.core, c.act),
        _ => (c.virt, c.core),
    }
}

/// `a = ½ (T − Tᵀ)`, row-major (`a[M n + N]` the weight of γ^(MN)), from
/// `t`, T column-major `n × n` (T_MN at `M + n N`) as `fb_mcscf::nac`
/// takes it; `InvalidConfig` naming `who` for a T not `n × n`, not finite
/// or not antisymmetric to [`ANTISYMMETRY`] of its largest element.
pub(crate) fn weights(who: &str, t: &[f64], n: usize) -> Result<Vec<f64>> {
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

/// The scratch ρ's build takes beside it: dm2_h's two rows.
pub(crate) fn rho_work(n: usize) -> Result<usize> {
    let (two, four) = ([n; 2], [n; 4]);
    Ok(
        einsum_scratch("ab,cd->abcd", &[&two, &two], &four)?.max(einsum_scratch(
            "abcd->abdc",
            &[&four],
            &four,
        )?),
    )
}

/// `dm2_h(ρ)` of the module's table, over ρ's dm1 and dm2, into `h`,
/// `n⁴`, δ `delta`; `work` holds [`rho_work`]'s. Enqueue-only.
#[track_caller]
pub(crate) fn dm2_hole(
    gpu: &GpuResources,
    n: usize,
    [r1, r2]: [Part<'_, f64>; 2],
    delta: Part<'_, f64>,
    h: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (two, four) = ([n; 2], [n; 4]);
    gpu.stream().zero(h)?;
    let ops = [(r1, &two[..]), (delta, &two[..])];
    einsum(gpu, "ab,cd->abcd", &ops, None, 2.0, (h, &four), work)?;
    einsum(
        gpu,
        "abcd->abdc",
        &[(r2, &four[..])],
        None,
        -1.0,
        (h, &four),
        work,
    )
}

/// A PC class's basis size `d`, its S₁'s columns and its tuples, from
/// `class`'s tables.
pub(crate) fn pc_shape(class: Class, c: &Counts) -> (usize, usize, usize) {
    let (d, extent) = class::sizes(class, c);
    let (rows, cols) = block(class, c);
    let tuples = if class == Class::Sir {
        rows * cols
    } else {
        extent
    };
    (d, class::n1(class, c.act), tuples)
}

/// The scratch a PC class's S₁ over ρ takes: S₁, `d × n1`, and its
/// einsum's.
pub(crate) fn s1_len(class: Class, c: &Counts) -> Result<usize> {
    let (d, n1, _) = pc_shape(class, c);
    let four = [c.act; 4];
    let work = if class == Class::Sir {
        0
    } else {
        einsum_scratch(S1, &[&four], &four)?
    };
    Ok(d * n1 + work)
}

/// A PC class's S₁ over ρ's parts into the head of `region`, `d × n1`
/// row-major, as pc's regrouping builds it over a state's RDMs (the
/// module's table). Enqueue-only.
#[track_caller]
pub(crate) fn s1_of(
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
