//! Computes the third derivative N‴(t_A, t_B, t_C) over every triple, by
//! polarization of a second line tangent of the gradient's adjoint
//! (`docs/nevpt2_cubic.md`, "The second line tangent", eq. line).
//!
//! The second line tangent g″ is the caller's closure: SC's
//! [`sc_cubic_product`](crate::nevpt2::cubic_product::sc_cubic_product),
//! PC's or a QD state's alike. Along the n lines t_A and the n (n − 1)
//! lines t_A ± t_B (A < B),
//!
//! ```text
//! N‴(t_A, t_A, t_C) = ⟨g″(t_A), t_C⟩
//! N‴(t_A, t_B, t_C) = ¼ ⟨g″(t_A + t_B) − g″(t_A − t_B), t_C⟩
//! ```
//!
//! each line's g″ paired with every coordinate's t_C by three gemms (ḧ̄
//! against ḣ_C, Λ̈ against Ḃ_C, Ÿ against ċ_C), as the Hessian's `hvp`
//! pairs. The lines are formed on the device a chunk at a time, by one gemm
//! a field over the stacks, the most the scratch holds. The raw tensor
//! T_ABC, symmetric in (A, B) by construction, is reported by its largest
//! |T_ABC − T_ACB| (its asymmetry over the index orders: two independent
//! line sets meet there) and added onto the caller's accumulator
//! symmetrized over the six orders.
//!
//! **The weight slot** (eq. dw3's D_ABC Ẽ): where the inputs' weights move,
//! each line carries its ẇ beside (ḣ, Ḃ, ċ), the caller's product answers
//! with p̈ on the host, and the pairing gains p̈·ẇ_C.
//!
//! **Under SC, before any line**, a coordinate whose population of an
//! empty perturber exceeds [`POPULATED`] of the coordinates' largest
//! population scale is refused (`docs/nevpt2_cubic.md`, "Where there is no
//! cubic"), each named, from the reports the Hessian's product made along
//! the coordinates.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mcscf::home;

use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::hessian_product::product_len;
use crate::nevpt2::sc_hvp::{EmptyReport, POPULATED};

/// [`product_terms`]' name in its errors.
const WHO: &str = "nevpt2::cubic::product_terms";

/// Returns the device doubles one line of a chunk takes over `n`
/// coordinates at `f`'s shape over `n_det` determinants.
///
/// They are the line's ḣ, Ḃ and ċ, its product ([`product_len`]), its
/// pairing with the coordinates and its coefficients over them.
/// [`product_terms`] runs as many lines a chunk as its scratch holds, at
/// least one; its host end holds `n` doubles a line of the chunk.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic::product::line_len;
/// use fb_mrpt::nevpt2::hessian_product::product_len;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(line_len(&f, 36, 9), 121 + 1210 + 36 + product_len(&f, 36) + 2 * 9);
/// ```
#[must_use]
pub fn line_len(f: &Functional, n_det: usize, n: usize) -> usize {
    let m2 = f.n_mo() * f.n_mo();
    m2 + f.counts.aux * m2 + n_det + product_len(f, n_det) + 2 * n
}

/// The line t_a + `sign` t_b's weight tangent (t_a alone where a = b) from
/// `w_dot`, `roots` a coordinate. A line's Σ_r ẇ_r is 0 as each
/// coordinate's is; where t_a and t_b nearly cancel, the sum's round-off is
/// not small beside the line's ẇ, and the largest entry takes it.
fn weight_line(w_dot: &[f64], roots: usize, a: usize, b: usize, sign: f64) -> Vec<f64> {
    let of = |x: usize| &w_dot[x * roots..(x + 1) * roots];
    if a == b {
        return of(a).to_vec();
    }
    let mut line: Vec<f64> = (of(a).iter().zip(of(b)))
        .map(|(u, v)| u + sign * v)
        .collect();
    let sum: f64 = line.iter().sum();
    if let Some(most) = line.iter_mut().max_by(|u, v| u.abs().total_cmp(&v.abs())) {
        *most -= sum;
    }
    line
}

/// The lines, in order: each t_A, then each pair's t_A + t_B and t_A − t_B.
fn lines(n: usize) -> Vec<(usize, usize, f64)> {
    let pairs: Vec<(usize, usize, f64)> = (0..n)
        .flat_map(|a| (a + 1..n).flat_map(move |b| [(a, b, 1.0), (a, b, -1.0)]))
        .collect();
    (0..n).map(|a| (a, a, 0.0)).chain(pairs).collect()
}

/// Under SC (`empty` the coordinates' reports), every coordinate whose
/// population of an empty perturber exceeds [`POPULATED`] of the largest
/// population scale, refused (the module's).
fn refusal(empty: &[EmptyReport]) -> Status {
    let scale = empty.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    let refused: Vec<String> = (empty.iter().enumerate())
        .filter(|(_, r)| scale > 0.0 && r.population > POPULATED * scale)
        .map(|(a, r)| format!("coordinate {a} ({:.3e} of {scale:.3e})", r.population))
        .collect();
    match refused.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "{WHO}: under SC, {} populate a perturber empty by symmetry, where the energy has no \
             third derivative: at a symmetric geometry use PC",
            refused.join(", ")
        ))),
    }
}

/// Adds the third derivative N‴ over every triple of the `n` coordinates
/// whose tangents are `stacks` onto `into`, symmetrized (the module's).
///
/// `stacks` is ḣ, Ḃ and ċ, `n_mo²`, `n_aux n_mo²` and `n_det` a
/// coordinate, on gpu0, and the weight slot's ẇ, a number a root and
/// coordinate on the host, or `None` at fixed weights; `into` is `n³` at
/// `(A n + B) n + C`. It returns the raw tensor's largest |T_ABC − T_ACB|,
/// which `raw`, `n³` on the host, holds after the call.
///
/// `product` writes one line's g″ into its second argument,
/// [`product_len`] doubles laid out as
/// [`sc_cubic_product`](crate::nevpt2::cubic_product::sc_cubic_product)'s,
/// along the line (ḣ, Ḃ, ċ, ẇ), ẇ `None` with no slot, and the line's p̈
/// into its third, a number a root, empty with no slot. `empty` is the
/// coordinates' reports of the Hessian's product under SC, one a
/// coordinate, and empty under PC.
/// `scratch` holds at least one [`line_len`] and the host end `n` doubles
/// a line of the chunk.
///
/// # Errors
/// `Numerical` naming every refused coordinate, before any line (the
/// module's); `InvalidConfig` for a scratch or a host end under one
/// line's, `Unsupported` for an extent past the BLAS's 32-bit dispatch,
/// both before anything is enqueued; `product`'s, a gemm's, an upload's
/// or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    le!(1, stacks.0.len())
        && eq!(stacks.0.len() % (f.n_mo() * f.n_mo()), 0)
        && eq!(stacks.1.len(), stacks.0.len() * f.counts.aux)
        && eq!(stacks.2.len() % (stacks.0.len() / (f.n_mo() * f.n_mo())), 0),
    "the stacks are whole coordinates"
)]
#[debug_requires(
    stacks.3.is_none_or(|w| {
        !w.is_empty() && w.len() % (stacks.0.len() / (f.n_mo() * f.n_mo())) == 0
    }),
    "ẇ is a number a root and coordinate"
)]
#[debug_requires(
    empty.is_empty() || empty.len() == stacks.0.len() / (f.n_mo() * f.n_mo()),
    "a report a coordinate, or none"
)]
#[debug_requires(
    eq!(raw.len(), (stacks.0.len() / (f.n_mo() * f.n_mo())).pow(3)) && eq!(into.len(), raw.len()),
    "raw and into are n³"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn product_terms<P, H>(
    gpu: &GpuResources,
    f: &Functional,
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    empty: &[EmptyReport],
    mut product: P,
    (scratch, host): (&mut impl DeviceSliceMut<f64>, &mut Option<H>),
    (raw, into): (&mut [f64], &mut [f64]),
) -> Result<f64>
where
    P: FnMut(
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
        &mut PartMut<'_, f64>,
        &mut [f64],
    ) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    refusal(empty)?;
    let m2 = f.n_mo() * f.n_mo();
    let n = stacks.0.len() / m2;
    let (bq, n_det) = (f.counts.aux * m2, stacks.2.len() / n);
    let per = line_len(f, n_det, n);
    let held = host.as_ref().map_or(0, HostSlice::len);
    let all = lines(n);
    let width = (scratch.len() / per).min(held / n).min(all.len());
    if width == 0 {
        return Err(Error::config(format!(
            "{WHO}: a scratch of {} doubles or a host end of {held} holds no line of {per} \
             doubles and {n}",
            scratch.len()
        )));
    }
    let x = Extents::new(f, n, n_det, width)?;
    let fields = [
        (stacks.0, 0, x.m2i),
        (stacks.1, m2, x.bqi),
        (stacks.2, m2 + bq, x.di),
    ];
    let w_dot = stacks.3;
    let roots = w_dot.map_or(0, |d| d.len() / n);
    let layout = Layout {
        gpu,
        x,
        fields,
        w_dot,
        roots,
    };
    #[expect(clippy::disallowed_macros, reason = "p̈, a number a root and line")]
    let mut p_ddot = vec![0.0; width * roots];
    raw.fill(0.0);
    for chunk in all.chunks(width) {
        let wj = blas_extent("a chunk", chunk.len()).map_err(|e| e.with_context(WHO))?;
        layout.coefficients(chunk, scratch, host)?;
        layout.form_lines(chunk.len(), wj, scratch)?;
        layout.products(chunk, scratch, &mut product, &mut p_ddot)?;
        layout.pair(chunk.len(), wj, scratch)?;
        layout.scatter(chunk, scratch, host, &p_ddot, raw)?;
    }
    Ok(add_symmetrized(n, raw, into))
}

/// The extents and the chunk's offsets [`product_terms`]' stages take,
/// each extent within the BLAS's 32-bit dispatch.
#[derive(Clone, Copy)]
struct Extents {
    /// The coordinates.
    n: usize,
    /// `n_mo²`.
    m2: usize,
    /// `n_aux n_mo²`.
    bq: usize,
    /// The determinants.
    n_det: usize,
    /// A product's doubles, [`product_len`].
    plen: usize,
    /// The coordinates.
    ni: i32,
    /// A product's doubles.
    pi: i32,
    /// `n_mo²`.
    m2i: i32,
    /// `n_aux n_mo²`.
    bqi: i32,
    /// The determinants.
    di: i32,
    /// Where the chunk's products start, past its lines field by field.
    at_products: usize,
    /// Where the chunk's pairing starts.
    at_paired: usize,
    /// Where the chunk's coefficients start.
    at_coefficients: usize,
}

impl Extents {
    /// The extents at `f`'s shape over `n` coordinates of `n_det`
    /// determinants, and the offsets of a chunk of `width` lines.
    ///
    /// # Errors
    /// `Unsupported` naming the first extent past the BLAS's 32-bit
    /// dispatch.
    fn new(f: &Functional, n: usize, n_det: usize, width: usize) -> Result<Self> {
        let m2 = f.n_mo() * f.n_mo();
        let bq = f.counts.aux * m2;
        let plen = product_len(f, n_det);
        let blas =
            |what: &str, extent: usize| blas_extent(what, extent).map_err(|e| e.with_context(WHO));
        let (ni, pi) = (blas("n", n)?, blas("a product", plen)?);
        let (m2i, bqi, di) = (
            blas("n_mo²", m2)?,
            blas("n_aux n_mo²", bq)?,
            blas("n_det", n_det)?,
        );
        let row = m2 + bq + n_det;
        // The chunk's tenants: the lines field by field, the products, the
        // pairing and the coefficients.
        let (at_products, at_paired, at_coefficients) =
            (width * row, width * (row + plen), width * (row + plen + n));
        Ok(Self {
            n,
            m2,
            bq,
            n_det,
            plen,
            ni,
            pi,
            m2i,
            bqi,
            di,
            at_products,
            at_paired,
            at_coefficients,
        })
    }
}

/// What [`product_terms`]' stages read: the chunk's layout in the scratch,
/// the stacks field by field and the weight slot.
struct Layout<'a> {
    gpu: &'a GpuResources,
    x: Extents,
    /// ḣ, Ḃ and ċ's stacks, each with its offset in a product and its
    /// rows a coordinate.
    fields: [(Part<'a, f64>, usize, i32); 3],
    /// The weight slot's ẇ, a number a root and coordinate.
    w_dot: Option<&'a [f64]>,
    /// The slot's roots, 0 with no slot.
    roots: usize,
}

impl Layout<'_> {
    /// The chunk's coefficients over the coordinates, a line a column,
    /// filled on the host end and uploaded to their run of `scratch`.
    #[track_caller]
    fn coefficients<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        chunk: &[(usize, usize, f64)],
        scratch: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
    ) -> Status {
        let Extents {
            n, at_coefficients, ..
        } = self.x;
        let (gpu, w) = (self.gpu, chunk.len());
        let mut end = home(host, "product terms'");
        let coefficients = &mut end[..n * w];
        coefficients.fill(0.0);
        for (j, &(a, b, sign)) in chunk.iter().enumerate() {
            coefficients[j * n + a] = 1.0;
            if a != b {
                coefficients[j * n + b] = sign;
            }
        }
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(scratch, at_coefficients, n * w), end)?
        )?;
        *host = Some(end);
        Ok(())
    }

    /// The chunk's `w` lines, each field the stacks times the
    /// coefficients, at the front of `scratch`.
    #[track_caller]
    fn form_lines(&self, w: usize, wj: i32, scratch: &mut impl DeviceSliceMut<f64>) -> Status {
        let Extents {
            n,
            ni,
            at_products,
            at_coefficients,
            ..
        } = self.x;
        let (gpu, fields) = (self.gpu, self.fields);
        // Each field of the lines: the stacks times the coefficients.
        let mut at = 0;
        let (mut front, back) = split_at_mut(scratch, at_products);
        let coefficients = part(&back, at_coefficients - at_products, n * w);
        for &(stack, _, rows) in &fields {
            let len = w * usize::try_from(rows).unwrap_or_default();
            let mut lines = part_mut(&mut front, at, len);
            gpu.gemm(
                OP_N,
                OP_N,
                rows,
                wj,
                ni,
                1.0,
                &stack,
                rows,
                &coefficients,
                ni,
                0.0,
                &mut lines,
                rows,
            )?;
            at += len;
        }
        Ok(())
    }

    /// The caller's `product` along each line of the chunk, its g″ into
    /// the chunk's products and its p̈ into `p_ddot`.
    #[track_caller]
    fn products<P>(
        &self,
        chunk: &[(usize, usize, f64)],
        scratch: &mut impl DeviceSliceMut<f64>,
        product: &mut P,
        p_ddot: &mut [f64],
    ) -> Status
    where
        P: FnMut(
            (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
            &mut PartMut<'_, f64>,
            &mut [f64],
        ) -> Status,
    {
        let Extents {
            m2,
            bq,
            n_det,
            plen,
            at_products,
            ..
        } = self.x;
        let (w, w_dot, roots) = (chunk.len(), self.w_dot, self.roots);
        // The lines and the products, disjoint runs of the scratch.
        let (lines, mut products) = split_at_mut(scratch, at_products);
        for (j, &(a, b, sign)) in chunk.iter().enumerate() {
            let slot = w_dot.map(|d| weight_line(d, roots, a, b, sign));
            let line = (
                part(&lines, j * m2, m2),
                part(&lines, w * m2 + j * bq, bq),
                part(&lines, w * (m2 + bq) + j * n_det, n_det),
                slot.as_deref(),
            );
            product(
                line,
                &mut part_mut(&mut products, j * plen, plen),
                &mut p_ddot[j * roots..(j + 1) * roots],
            )?;
        }
        Ok(())
    }

    /// The chunk's pairing, `w × n`: each field of the products against
    /// the stacks.
    #[track_caller]
    fn pair(&self, w: usize, wj: i32, scratch: &mut impl DeviceSliceMut<f64>) -> Status {
        let Extents {
            n,
            plen,
            ni,
            pi,
            at_products,
            at_paired,
            ..
        } = self.x;
        let (gpu, fields) = (self.gpu, self.fields);
        // The pairing, w × n: each field of the products against the stacks.
        let (front, mut back) = split_at_mut(scratch, at_paired);
        let mut paired = part_mut(&mut back, 0, w * n);
        for (i, &(stack, offset, rows)) in fields.iter().enumerate() {
            let len = (w - 1) * plen + usize::try_from(rows).unwrap_or_default();
            let products = part(&front, at_products + offset, len);
            let beta = if i == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_T,
                OP_N,
                wj,
                ni,
                rows,
                1.0,
                &products,
                pi,
                &stack,
                rows,
                beta,
                &mut paired,
                wj,
            )?;
        }
        Ok(())
    }

    /// The chunk's pairing read down through the host end and added onto
    /// `raw` at each line's triples, with p̈·ẇ_C under a weight slot.
    #[track_caller]
    fn scatter<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        chunk: &[(usize, usize, f64)],
        scratch: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
        p_ddot: &[f64],
        raw: &mut [f64],
    ) -> Status {
        let Extents { n, at_paired, .. } = self.x;
        let (gpu, w, w_dot, roots) = (self.gpu, chunk.len(), self.w_dot, self.roots);
        let end = home(host, "product terms'");
        let end = turn_read!(
            gpu.stream()
                .download(end, &part(&*scratch, at_paired, w * n))?
        )?;
        for (j, &(a, b, sign)) in chunk.iter().enumerate() {
            let weight = if a == b { 1.0 } else { 0.25 * sign };
            for c in 0..n {
                let mut v = weight * end[j + w * c];
                if let Some(d) = w_dot {
                    // p̈·ẇ_C, the pairing's weight row.
                    let (p, w) = (&p_ddot[j * roots..], &d[c * roots..(c + 1) * roots]);
                    v += weight * p.iter().zip(w).map(|(p, w)| p * w).sum::<f64>();
                }
                raw[(a * n + b) * n + c] += v;
                if a != b {
                    raw[(b * n + a) * n + c] += v;
                }
            }
        }
        *host = Some(end);
        Ok(())
    }
}

/// Adds the raw tensor `raw`, `n³`, onto `into` symmetrized over the six
/// orders, and returns its largest |T_ABC − T_ACB|.
fn add_symmetrized(n: usize, raw: &[f64], into: &mut [f64]) -> f64 {
    let mut asymmetry = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                let t = |x: usize, y: usize, z: usize| raw[(x * n + y) * n + z];
                asymmetry = asymmetry.max((t(a, b, c) - t(a, c, b)).abs());
                into[(a * n + b) * n + c] += (t(a, b, c) + t(a, c, b) + t(b, c, a)) / 3.0;
            }
        }
    }
    asymmetry
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coordinate's report: `population` of the empty perturbers it
    /// populates over the scale `scale`.
    fn report(population: f64, scale: f64) -> EmptyReport {
        EmptyReport {
            population,
            scale,
            ..EmptyReport::default()
        }
    }

    /// The refusal at a symmetric (C2v) water under SC, its nine
    /// Cartesians with the molecule in the yz plane: the three x
    /// coordinates leave the plane and populate the perturbers empty by
    /// symmetry, the in-plane six leave them at round-off; every refused
    /// coordinate is named, and none in the plane is.
    #[test]
    fn a_symmetric_water_refuses_every_coordinate_out_of_its_plane() {
        let reports: Vec<EmptyReport> = (0..9)
            .map(|x| match x % 3 {
                0 => report(3e-3, 0.4),
                _ => report(1e-16, 0.4),
            })
            .collect();
        let message = refusal(&reports).unwrap_err().to_string();
        for x in [0, 3, 6] {
            assert!(message.contains(&format!("coordinate {x} ")), "{message}");
        }
        for x in [1, 2, 4, 5, 7, 8] {
            assert!(!message.contains(&format!("coordinate {x} ")), "{message}");
        }
        assert!(message.contains("use PC"), "{message}");
    }

    /// No report (PC), or none past the bar: no refusal.
    #[test]
    fn nothing_populated_is_no_refusal() {
        assert!(refusal(&[]).is_ok());
        assert!(refusal(&[report(1e-12, 0.4), report(0.0, 0.0)]).is_ok());
    }

    /// A line's weight tangent sums to 0 far under its own size where two
    /// coordinates' nearly cancel.
    #[test]
    fn a_nearly_cancelled_lines_weight_tangent_still_sums_to_zero() {
        let w_dot = [0.3, -0.1, -0.2, 0.3 + 1e-9, -0.1 + 3e-10, -0.2 - 1.3e-9];
        let line = weight_line(&w_dot, 3, 0, 1, -1.0);
        assert!(line.iter().sum::<f64>().abs() <= 1e-15 * 1e-9, "{line:?}");
        for (got, want) in line.iter().zip([-1e-9, -3e-10, 1.3e-9]) {
            assert!((got - want).abs() < 1e-16, "{got:e}");
        }
        assert_eq!(weight_line(&w_dot, 3, 1, 1, 0.0), w_dot[3..]);
    }

    /// The lines: each t_A, then each pair's two signs, n² in all.
    #[test]
    fn the_lines_are_every_coordinate_then_every_pairs_two_signs() {
        let got = lines(3);
        assert_eq!(got.len(), 9);
        assert_eq!(&got[..3], &[(0, 0, 0.0), (1, 1, 0.0), (2, 2, 0.0)]);
        assert_eq!(&got[3..5], &[(0, 1, 1.0), (0, 1, -1.0)]);
    }
}
