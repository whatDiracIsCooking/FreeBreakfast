//! `nevpt2_cubic_response`'s stacks taken onto the Cartesians projected
//! onto the coordinates' span (the step's doc, stage 8; the `parts`
//! module's), and the parts' host arrays and tenants, in a module of its
//! own beside the body, which would pass its length's cap with them.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::nevpt2::cubic::one_root;
use fb_mcscf::nevpt2::hessian::accumulate;

use super::super::tenants::PartSpans;
use super::body::up;
use crate::steps::GPU0;

/// `into`, `n_x` columns of `len`, column x the sum over `w`'s rows i of
/// `w[i n_x + x]` times column i of `column`: a coordinates' stack taken
/// onto the projected Cartesians at `w` = Q, a Cartesians' at `w` = P.
pub(super) fn expand(
    w: &[f64],
    n_x: usize,
    (len, column): (usize, impl Fn(usize, usize) -> f64),
    into: &mut [f64],
) {
    into[..n_x * len].fill(0.0);
    for i in 0..w.len() / n_x {
        for x in 0..n_x {
            let weight = w[i * n_x + x];
            if weight != 0.0 {
                for (l, v) in into[x * len..(x + 1) * len].iter_mut().enumerate() {
                    *v += weight * column(i, l);
                }
            }
        }
    }
}

/// `t`, `n³`, projected by the symmetric `n × n` `p` on every index,
/// through `next` of `t`'s size.
pub(in crate::steps::nevpt2::cubic) fn project(
    t: &mut [f64],
    p: &[f64],
    n: usize,
    next: &mut [f64],
) {
    for axis in 0..3 {
        let stride = n.pow(2 - axis);
        for (e, o) in next.iter_mut().enumerate() {
            let (hi, i, lo) = (e / (stride * n), e / stride % n, e % stride);
            *o = (0..n)
                .map(|j| p[i * n + j] * t[(hi * n + j) * stride + lo])
                .sum();
        }
        t.copy_from_slice(next);
    }
}

/// The parts' host arrays, on the heap from `mem_budget`: P, the
/// projected stacks and λ^x, γ and Γ, the Lagrangian's (Z, z), the
/// skeleton's pieces, the zero k = 3 and the cubics the body writes.
pub(super) struct Host {
    pub(super) r: HeapBuf<f64>,
    pub(super) p: HeapBuf<f64>,
    pub(super) kappa: HeapBuf<f64>,
    pub(super) kappa_nr: HeapBuf<f64>,
    pub(super) kappa_oo: HeapBuf<f64>,
    pub(super) zc: HeapBuf<f64>,
    pub(super) z: HeapBuf<f64>,
    pub(super) shares: HeapBuf<f64>,
    pub(super) cp_o: HeapBuf<f64>,
    pub(super) cp_c: HeapBuf<f64>,
    pub(super) lambda: HeapBuf<f64>,
    pub(super) gamma: HeapBuf<f64>,
    pub(super) gamma2: HeapBuf<f64>,
    pub(super) multipliers: HeapBuf<f64>,
    pub(super) phi: HeapBuf<f64>,
    pub(super) density: HeapBuf<f64>,
    pub(super) weight: HeapBuf<f64>,
    pub(super) w: HeapBuf<f64>,
    pub(super) raw: HeapBuf<f64>,
    pub(super) zero: HeapBuf<f64>,
    pub(super) total: HeapBuf<f64>,
    pub(super) next: HeapBuf<f64>,
}

impl Host {
    /// The arrays at `k` coordinates over `x` Cartesians, `n` AOs, `q` aux
    /// functions, `m` orbitals and `a` active ones, `count` pairs and
    /// `dim` determinants.
    pub(super) fn new(
        budget: &Budget<'_>,
        (k, x): (usize, usize),
        (n, q, m, a): (usize, usize, usize, usize),
        (count, dim): (usize, usize),
    ) -> Host {
        let (m2, per, x3) = (m * m, count + dim, x.pow(3));
        let heap = |len: usize| budget.heap(len);
        Host {
            r: heap(k * x),
            p: heap(x * x),
            kappa: heap(x * m2),
            kappa_nr: heap(x * m2),
            kappa_oo: heap(x * m2),
            zc: heap(x * m2),
            z: heap(x * per),
            shares: heap(x * count),
            cp_o: heap(x * count),
            cp_c: heap(x * dim),
            lambda: heap(x * per),
            gamma: heap(a * a),
            gamma2: heap(a.pow(4)),
            multipliers: heap(per),
            phi: heap(x * x),
            density: heap(n * n),
            weight: heap(n * n),
            w: heap(q * q),
            raw: heap(x3),
            zero: heap(x3),
            total: heap(x3),
            next: heap(x3),
        }
    }
}

/// [`PartSpans`] carved: the body's spans, kept for [`parts`], and the
/// tenants the body's product stage fills first ([`PartTenants::start`],
/// [`PartTenants::first_order`]).
pub(super) struct PartTenants<'l> {
    pub(super) body: Option<one_root::Spans>,
    pub(super) r: DeviceScratch<'l, f64>,
    pub(super) stacks: [DeviceScratch<'l, f64>; 6],
    pub(super) first: [DeviceScratch<'l, f64>; 3],
    pub(super) adjoint: [DeviceScratch<'l, f64>; 4],
    pub(super) arrays: [DeviceScratch<'l, f64>; 2],
    pub(super) line: DeviceScratch<'l, f64>,
    pub(super) h_line: Option<PinnedScratch<'l, f64>>,
    pub(super) h_chunk: Option<PinnedScratch<'l, f64>>,
}

impl PartSpans {
    /// The tenants on `lease`, the body's spans kept for [`parts`].
    pub(super) fn carve<'l>(self, lease: &'l Lease<'_>) -> PartTenants<'l> {
        let dev = |span| lease.device(GPU0, span);
        PartTenants {
            body: Some(self.body),
            r: dev(self.q),
            stacks: self.stacks.map(dev),
            first: self.first.map(dev),
            adjoint: self.adjoint.map(dev),
            arrays: self.arrays.map(dev),
            line: dev(self.line),
            h_line: Some(lease.pinned(GPU0, self.h_line)),
            h_chunk: Some(lease.pinned(GPU0, self.h_chunk)),
        }
    }
}

impl PartTenants<'_> {
    /// R = Q as `k × 3 n_atom` column-major up from `rows`, Q's `k × 3
    /// n_atom` rows, through `io`, then the device stacks ḣ, Ḃ and ċ
    /// (`k` coordinates of `lens`) taken onto the projected Cartesians,
    /// and 𝔞^C zeroed for [`PartTenants::first_order`].
    ///
    /// # Errors
    /// An upload's failure and [`accumulate`]'s.
    pub(super) fn start<'p>(
        &mut self,
        held: &mut Held<'_>,
        (rows, host): (&[f64], &mut Host),
        io: PinnedScratch<'p, f64>,
        (stacks, lens): ([Part<'_, f64>; 3], [usize; 3]),
    ) -> Result<PinnedScratch<'p, f64>> {
        let (r, x) = (&mut host.r, self.stacks[0].len() / lens[0].max(1));
        let k = rows.len() / x;
        for c in 0..k {
            for y in 0..x {
                r[c + k * y] = rows[c * x + y];
            }
        }
        let io = up(held, io, &r[..k * x], &mut self.r)?;
        let gpu = held.gpu(GPU0);
        let q = part(&self.r, 0, k * x);
        for ((stack, chunk), len) in self.stacks[..3].iter_mut().zip(stacks).zip(lens) {
            let into = &mut part_mut(stack, 0, x * len);
            gpu.stream().zero(into)?;
            accumulate(gpu, (q, k), (0, k), (chunk, len), into)?;
        }
        for (stack, len) in self.first.iter_mut().zip(lens) {
            gpu.stream().zero(&mut part_mut(stack, 0, x * len))?;
        }
        Ok(io)
    }

    /// The 𝔞^C of a run of `count` coordinates from `x0` (the Hessian's
    /// product's ḣ̄, Λ̇ and ẏ fields, `product` the run's, each `lens` a
    /// coordinate) onto the projected Cartesians' stacks.
    ///
    /// # Errors
    /// [`accumulate`]'s.
    pub(super) fn first_order(
        &mut self,
        gpu: &GpuResources,
        (x0, count): (usize, usize),
        (product, lens): (Part<'_, f64>, [usize; 3]),
    ) -> Status {
        let x = self.first[0].len() / lens[0].max(1);
        let k = self.r.len() / x;
        let q = part(&self.r, 0, k * x);
        let mut at = 0;
        for (stack, len) in self.first.iter_mut().zip(lens) {
            let chunk = part(&product, at, count * len);
            let into = &mut part_mut(stack, 0, x * len);
            accumulate(gpu, (q, k), (x0, count), (chunk, len), into)?;
            at += count * len;
        }
        Ok(())
    }
}
