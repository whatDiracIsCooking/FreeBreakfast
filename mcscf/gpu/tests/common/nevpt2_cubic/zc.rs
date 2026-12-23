//! The NEVPT2 cubic harness's z^c,A (`docs/nevpt2_cubic.md`, "The 2n+1
//! form", eq. zcx): the first-order response of the inactive multipliers
//! along every coordinate's path, the Richardson central difference of
//! their closed form at [`point`](super::point)'s point.
//!
//! - **The forward function** ([`evaluate`]): z^c re-solved at a set of
//!   inputs (h_MO, B_MO, the root) by the gradient's closed form
//!   (`docs/nevpt2_gradient.md`, "The inactive multipliers z^c"):
//!   E_corr's adjoint (h̄, Λ) by `sc_adjoint` over the contraction's walk
//!   (PC's at [`PC_FLOOR`]), with ε; A = X − Xᵀ, X = 2 h h̄ + 2 Σ_L B^L Λ_L
//!   on the host, the orbital source term in the MO basis
//!   (`fb_mcscf::nevpt2::hessian_product`'s "X and A"); then
//!   `zc::multipliers(A, ε)`. Beside it f's inactive blocks, the builders'
//!   (`builders_tangent`'s value).
//! - **Along a coordinate** ([`zc_at`]): at `Point::inputs_at(s d, s x^d)`,
//!   κ_oo^d included, so f's inactive blocks stay diagonal to first order,
//!   eq. zcx's premise.
//! - **The ladder** ([`Ladder`]): the central differences D(h), D(2h) and
//!   D(4h) along each Cartesian coordinate, of z^c and of f's off-diagonal
//!   inactive pairs; the Richardson value R(h) = (4 D(h) − D(2h)) / 3 and
//!   its error bar |R(h) − R(2h)| + 1.5 σ / h, σ one evaluation's rounding
//!   bound (R's weights 4/3 and 1/3 on D(h)'s σ/h and D(2h)'s σ/2h).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, part_mut, split_at_mut, syevd_lwork};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES, sc_adjoint};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::tangent::builders_tangent;
use fb_mcscf::nevpt2::{pc_adjoint, sc_adjoint as sc_walk, zc};

use super::super::qd_point::ledger;
use super::super::water::{self, BATCH, Contraction};
use super::point::{PC_FLOOR, Point};

/// What [`evaluate`] leaves at one set of inputs.
pub struct At {
    /// z^c, `n_mo²` column-major, and `zc::multipliers`' report.
    pub zc: Vec<f64>,
    pub report: zc::Multipliers,
    /// One evaluation's rounding bound on each z^c_pq: A's, `n_mo²` unit
    /// roundoffs of X's largest element (A = X − Xᵀ cancels X's terms, so
    /// its error is X's scale, not its own), over 2 |ε_p − ε_q|; 0 off
    /// the inactive pairs.
    pub rounding: Vec<f64>,
    /// f's off-diagonal inactive pairs ([`off_diagonal`]) and their
    /// rounding bound, `n_mo²` unit roundoffs of the blocks' largest.
    pub f_off: Vec<f64>,
    pub f_rounding: f64,
}

/// f's inactive pairs p > q, symmetrized, the core's then the virtuals':
/// `f_core` (`n_core²`) and `f_virt` (`n_virt²`) as `builders_tangent`
/// lays them out.
pub fn off_diagonal(f_core: &[f64], f_virt: &[f64], (nc, nv): (usize, usize)) -> Vec<f64> {
    let mut out = Vec::new();
    for (block, n) in [(f_core, nc), (f_virt, nv)] {
        for p in 0..n {
            for q in 0..p {
                out.push(0.5 * (block[q + n * p] + block[p + n * q]));
            }
        }
    }
    out
}

/// z^c and f at each of `inputs`, `(h_MO, B_MO, root)` in the point's
/// layouts, under the point's contraction (the module's doc).
///
/// # Panics
/// If a library call fails.
#[allow(
    clippy::too_many_lines,
    reason = "the buffers, then the evaluation, in order"
)]
pub fn evaluate(point: &Point, inputs: &[(&[f64], &[f64], &[f64])]) -> Vec<At> {
    let w = &point.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let (m2, nv, dim) = (m * m, m - nc - a, point.root.len());
    let q = point.b_mo.len() / m2;
    let f = Functional {
        counts: Counts {
            aux: q,
            core: nc,
            act: a,
            virt: nv,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    };
    let owner = ledger();
    let budget = owner.budget("zc");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    let alpha = StringSet::new(a, w.electrons.0).unwrap();
    let beta = StringSet::new(a, w.electrons.1).unwrap();
    let tables = ledger();
    let mut at = Layout::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut sets = (
        DeviceStringSet::new(lease.device(0, spans.0), &alpha),
        DeviceStringSet::new(lease.device(0, spans.1), &beta),
    );
    for (set, of) in [(&mut sets.0, &alpha), (&mut sets.1, &beta)] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(of));
        drop(set.upload(stream, of, staging).unwrap().sync().unwrap());
    }

    let order = dim.max(a.pow(3)).max(2 * a * a).max(m);
    let lwork = syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap();
    let walks = [
        sc_walk::class_energies_adjoint_scratch(&f.counts, BATCH).unwrap(),
        pc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH, lwork).unwrap(),
        f.adjoint_scratch(dim).unwrap(),
    ];
    let (adjoint_device, adjoint_pinned) =
        (walks.iter()).fold((1, 1), |l, w| (l.0.max(w.0), l.1.max(w.1)));
    let (tangent_device, tangent_pinned) = f.tangent_scratch(dim).unwrap();
    let mut scratch = budget.device::<f64>(0, adjoint_device.max(tangent_device + f.outputs_len()));
    let host_len = [adjoint_pinned, tangent_pinned, q * m2, dim]
        .into_iter()
        .max()
        .unwrap_or(1);
    let mut host = Some(budget.pinned::<f64>(0, host_len));
    let (mut host_info, mut info) = (Some(budget.pinned::<i32>(0, 1)), budget.device::<i32>(0, 1));
    let [mut h_mo, mut b_mo, mut vector, mut h_bar, mut lambda, mut y] =
        [m2, q * m2, dim, m2, q * m2, dim].map(|len| budget.device::<f64>(0, len));
    let [mut arrays, mut bars] = [f.arrays_len(); 2].map(|len| budget.device::<f64>(0, len));
    let floor = match point.contraction {
        Contraction::Sc => 0.0,
        Contraction::Pc => PC_FLOOR,
    };

    let mut one = |(h, b, root): (&[f64], &[f64], &[f64])| -> Result<At> {
        for (from, to) in [(h, &mut h_mo), (b, &mut b_mo), (root, &mut vector)] {
            let mut end = host.take().expect("the host end is home");
            end[..from.len()].copy_from_slice(from);
            host = Some(
                stream
                    .upload(&mut part_mut(to, 0, from.len()), end)?
                    .sync()?,
            );
        }
        let (_, epsilon) = sc_adjoint(
            &gpu,
            &f,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&sets.0, &sets.1),
            (&part(&vector, 0, dim), Parity::None),
            |built, energy_bars, onto, host, scratch| {
                water::walk_at(
                    (point.contraction, floor),
                    &gpu,
                    &f,
                    (built, energy_bars, onto, host, scratch),
                    (&mut host_info, &mut info),
                )
            },
            (&mut arrays, &mut bars),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, dim),
            ),
            &mut host,
            &mut scratch,
        )?;
        let mut read = |from: &fb_core_gpu::budget::DeviceBuf<f64>, len: usize| {
            let end = host.take().expect("the host end is home");
            let end = stream.download(end, &part(from, 0, len))?.sync()?;
            let v = end[..len].to_vec();
            host = Some(end);
            Result::Ok(v)
        };
        let (bar_h, bar_b) = (read(&h_bar, m2)?, read(&lambda, q * m2)?);

        // X = 2 h h̄ + 2 Σ_L B^L Λ_L, B and Λ `[p][q][L]`; A = X − Xᵀ.
        let mut x = vec![0.0; m2];
        for p in 0..m {
            for r in 0..m {
                let (b_pr, h_pr) = (&b[q * (r + m * p)..][..q], h[r + m * p]);
                for s in 0..m {
                    let bl: f64 = (b_pr.iter().zip(&bar_b[q * (s + m * r)..][..q]))
                        .map(|(u, v)| u * v)
                        .sum();
                    x[p + m * s] += 2.0 * (h_pr * bar_h[s + m * r] + bl);
                }
            }
        }
        let source: Vec<f64> = (0..m2).map(|k| x[k] - x[k / m + m * (k % m)]).collect();
        let mut z = vec![0.0; m2];
        let report = zc::multipliers(&f, &source, &epsilon, &mut z)?;
        let x_max = x.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let resolution = m2 as f64 * (f64::EPSILON / 2.0) * x_max;
        let mut rounding = vec![0.0; m2];
        for (first, last) in [(0, nc), (nc + a, m)] {
            for p in first..last {
                for r in first..p {
                    let v = resolution / (2.0 * (epsilon[p] - epsilon[r]).abs());
                    (rounding[p + m * r], rounding[r + m * p]) = (v, v);
                }
            }
        }

        // f's inactive blocks: the builders' value, no direction.
        let (mut value, mut rest) = split_at_mut(&mut scratch, f.outputs_len());
        let (mut none, mut work) = split_at_mut(&mut rest, 0);
        let (got, _) = builders_tangent(
            &gpu,
            &f,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&sets.0, &sets.1),
            &part(&vector, 0, dim),
            (part(&h_mo, 0, 0), part(&b_mo, 0, 0), part(&vector, 0, 0)),
            (&mut value, &mut none),
            &mut host,
            &mut work,
        )?;
        let mut down = |from: &fb_core_gpu::device::Part<'_, f64>, len: usize| {
            let end = host.take().expect("the host end is home");
            let end = stream.download(end, &part(from, 0, len))?.sync()?;
            let v = end[..len].to_vec();
            host = Some(end);
            Result::Ok(v)
        };
        let (f_core, f_virt) = (down(&got.f_core, nc * nc)?, down(&got.f_virt, nv * nv)?);
        let f_max = (f_core.iter().chain(&f_virt)).fold(0.0_f64, |l, v| l.max(v.abs()));
        Ok(At {
            zc: z,
            report,
            rounding,
            f_off: off_diagonal(&f_core, &f_virt, (nc, nv)),
            f_rounding: m2 as f64 * (f64::EPSILON / 2.0) * f_max,
        })
    };
    (inputs.iter())
        .map(|&i| one(i).unwrap_or_else(|e| panic!("z^c at a moved point: {e}")))
        .collect()
}

/// z^c and f at R₀ + `s d` and the parameters `s x^d` (the module's
/// "Along a coordinate").
///
/// # Panics
/// [`evaluate`]'s, and `Point::inputs_at`'s.
pub fn zc_at(point: &Point, s: f64, d: &[f64]) -> At {
    let x = point.along(d);
    let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
    let at = point.inputs_at(&scale(d), (&scale(&x.kappa), &scale(&x.c_dot)));
    evaluate(point, &[(&at.h_mo, &at.b_mo, &at.root)])
        .pop()
        .expect("one")
}

/// The ladder's steps, in units of the smallest.
pub const STEPS: [f64; 3] = [1.0, 2.0, 4.0];
/// The ratio's tolerance about 4, the stencil's order (`docs/nevpt2_cubic.md`,
/// "The bars", the references' ladders), and how far past its rounding a
/// spread must be for its ratio to be read.
pub const RATIO: (f64, f64) = (4.0, 0.8);
pub const RESOLVED: f64 = 10.0;

/// The central differences D(k h), k in [`STEPS`], of `len` components
/// along each of `coordinates` directions, coordinate-major, and one
/// evaluation's rounding bound on each component (the module's doc).
pub struct Ladder {
    pub h: f64,
    pub len: usize,
    pub d: [Vec<f64>; 3],
    pub rounding: Vec<f64>,
}

/// What the ratio check saw: the components it read (their spread past
/// [`RESOLVED`] times its rounding), the ratio farthest from 4 among them,
/// and the largest spread over its rounding.
#[derive(Debug)]
pub struct Ratios {
    pub resolved: usize,
    pub worst: f64,
    pub visibility: f64,
}

impl Ladder {
    /// The rounding bound on D(h) − D(2h) at component `c`.
    fn spread_rounding(&self, c: usize) -> f64 {
        1.5 * self.rounding[c % self.len] / self.h
    }

    /// R(h) and its error bar, |R(h) − R(2h)| + 1.5 σ / h, each component.
    pub fn richardson(&self) -> (Vec<f64>, Vec<f64>) {
        let [d1, d2, d4] = &self.d;
        (0..d1.len())
            .map(|c| {
                let r1 = (4.0 * d1[c] - d2[c]) / 3.0;
                let r2 = (4.0 * d2[c] - d4[c]) / 3.0;
                (r1, (r1 - r2).abs() + self.spread_rounding(c))
            })
            .unzip()
    }

    /// The ratio (D(2h) − D(4h)) / (D(h) − D(2h)) over the components of
    /// `range` (within a coordinate's `len`) whose spread is past
    /// [`RESOLVED`] times its rounding.
    ///
    /// # Errors
    /// The first such ratio off 4 by more than [`RATIO`]'s tolerance, or
    /// no component resolved.
    pub fn ratios(&self, range: std::ops::Range<usize>) -> std::result::Result<Ratios, String> {
        let [d1, d2, d4] = &self.d;
        let mut out = Ratios {
            resolved: 0,
            worst: RATIO.0,
            visibility: 0.0,
        };
        for c in (0..d1.len()).filter(|c| range.contains(&(c % self.len))) {
            let (s1, s2) = (d1[c] - d2[c], d2[c] - d4[c]);
            let noise = self.spread_rounding(c);
            if noise > 0.0 {
                out.visibility = out.visibility.max(s1.abs() / noise);
            }
            if s1.abs() <= RESOLVED * noise || noise == 0.0 {
                continue;
            }
            out.resolved += 1;
            let ratio = s2 / s1;
            if (ratio - RATIO.0).abs() > (out.worst - RATIO.0).abs() {
                out.worst = ratio;
            }
            if (ratio - RATIO.0).abs() > RATIO.1 {
                return Err(format!(
                    "component {} of coordinate {}: the ladder's ratio is {ratio} (spreads {s1:e}, \
                     {s2:e}, rounding {noise:e})",
                    c % self.len,
                    c / self.len
                ));
            }
        }
        match out.resolved {
            0 => Err("no component's spread is past ten times its rounding".to_owned()),
            _ => Ok(out),
        }
    }
}
