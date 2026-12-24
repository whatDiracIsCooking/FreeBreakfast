//! `fb_mcscf::nevpt2::cubic::skeleton_second::skeleton_second` (tier 4):
//! k = 2 of N (`docs/nevpt2_cubic.md`, "The correlation energy's third
//! derivative"), check (a) of the module.
//!
//! The point is the cubic harness's skew water at R₀
//! (`common::nevpt2_cubic::point::water`, cc-pVDZ / cc-pVDZ-JKFIT, its
//! committed start's orthonormal orbitals). Seeded (`TAKEN`): N's adjoint
//! (h̄, Λ) symmetric with elements of order one, and over every coordinate
//! C a first-order adjoint (h̄^C, Λ^C), symmetric, and κ^C antisymmetric
//! of unit norm. The device takes the coordinates in two runs, every
//! coordinate's or, the fast representative, one coordinate each.
//!
//! - **Against the single builds**: S against `adjoint_xy`'s build at each
//!   coordinate's â^C = 𝔞^C + κ^C a − a κ^C formed on the host, X with it,
//!   the host's four Hessians added and the sum over the splits taken on
//!   the host: the same arithmetic, within 1e-12 of S's largest element.
//! - **The one-index term**: S at zero first-order adjoints against the
//!   sum over the splits of the central difference of Φ at the adjoint
//!   e^{sκ^C} a e^{−sκ^C} (each Λ_Q and h̄, X with them), whose derivative
//!   at 0 is κ^C a − a κ^C. Φ is linear in the adjoint, so the difference's
//!   truncation is h²/6 of the third commutator, at most 4 h²/6 ≈ 7e-9 of
//!   it at h = 1e-4 and |κ| = 1, and its rounding about 1e-14 / h of Φ,
//!   1e-10: each under the bar, 1e-7 of S's largest element
//!   (`docs/nevpt2_hessian.md`, "The bars", first row).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Lease, PinnedBuf};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton, Tenants};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::cubic::skeleton_second::{skeleton_second, skeleton_second_scratch};

use crate::common::fd;
use crate::common::nevpt2_cubic::point;
use crate::common::water::{self, EriS, Run, Shared};

/// The difference's step, the adjoint's seed, and the first-order
/// adjoints' and κ's seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 1e-4,
    seed: 5215,
    directions: [52_151, 52_152],
};
/// S against the single builds, of S's largest element.
const SAME: f64 = 1e-12;
/// The one-index term against the difference, of its largest element.
const DIFFERENCE: f64 = 1e-7;
/// The runs of coordinates the device takes: every coordinate's, and the
/// representative's two.
const EVERY: [Range<usize>; 2] = [0..4, 4..9];
const TWO: [Range<usize>; 2] = [2..3, 7..8];

/// `len` seeded values of order one, `seed`'s stream.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let scale = (len as f64).sqrt();
    fd::direction(seed, len)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

/// `x` (`count` blocks `(Q, p, r)` at `Q + count (p + m r)`) symmetrized
/// over each block's orbital pair.
fn symmetric(x: &[f64], count: usize, m: usize) -> Vec<f64> {
    (0..x.len())
        .map(|at| {
            let (k, p, r) = (at % count, (at / count) % m, at / (count * m));
            0.5 * (x[at] + x[k + count * (r + m * p)])
        })
        .collect()
}

/// A seeded antisymmetric `m × m` of unit norm.
fn antisymmetric(seed: u64, m: usize) -> Vec<f64> {
    let x = seeded(seed, m * m);
    let k: Vec<f64> = (0..m * m)
        .map(|e| 0.5 * (x[e] - x[(e % m) * m + e / m]))
        .collect();
    let norm = k.iter().map(|v| v * v).sum::<f64>().sqrt();
    k.into_iter().map(|v| v / norm).collect()
}

/// `op(A) B`, A `rows × inner` (transposed when `t`, then stored `inner ×
/// rows`), B `inner × cols`, column-major.
fn mul(a: &[f64], (rows, inner): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for j in 0..cols {
        for k in 0..inner {
            let bkj = b[k + inner * j];
            for i in 0..rows {
                let aik = if t { a[k + inner * i] } else { a[i + rows * k] };
                out[i + rows * j] += aik * bkj;
            }
        }
    }
    out
}

/// `L M Rᵀ` on each of the `count` blocks of `x` (`Q + count (p + m r)`).
fn sandwich(l: &[f64], x: &[f64], r: &[f64], (count, m): (usize, usize)) -> Vec<f64> {
    let mut half = vec![0.0; x.len()];
    for s2 in 0..m {
        for s1 in 0..m {
            for p in 0..m {
                let u = l[p + m * s1];
                let (to, from) = (count * (p + m * s2), count * (s1 + m * s2));
                for k in 0..count {
                    half[to + k] += u * x[from + k];
                }
            }
        }
    }
    let mut out = vec![0.0; x.len()];
    for s2 in 0..m {
        for col in 0..m {
            let u = r[col + m * s2];
            for p in 0..m {
                let (to, from) = (count * (p + m * col), count * (p + m * s2));
                for k in 0..count {
                    out[to + k] += half[from + k] * u;
                }
            }
        }
    }
    out
}

/// κ x − x κ on each of the `count` blocks of `x`.
fn commutator(kappa: &[f64], x: &[f64], (count, m): (usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for r in 0..m {
        for p in 0..m {
            let to = count * (p + m * r);
            for s in 0..m {
                let (left, right) = (kappa[p + m * s], kappa[s + m * r]);
                let (sr, ps) = (count * (s + m * r), count * (p + m * s));
                for k in 0..count {
                    out[to + k] += left * x[sr + k] - x[ps + k] * right;
                }
            }
        }
    }
    out
}

/// e^{sκ} by its series.
fn exponential(kappa: &[f64], s: f64, m: usize) -> Vec<f64> {
    let identity: Vec<f64> = (0..m * m)
        .map(|e| f64::from(u8::from(e % (m + 1) == 0)))
        .collect();
    let (mut u, mut term) = (identity.clone(), identity);
    for k in 1..=12 {
        term = mul(&term, (m, m), false, kappa, m)
            .into_iter()
            .map(|v| v * s / f64::from(k))
            .collect();
        u.iter_mut().zip(&term).for_each(|(a, b)| *a += b);
    }
    u
}

/// X = 2 h_MO h̄ + 2 Σ_Q B_Q Λ_Q.
fn x_of(
    h_mo: &[f64],
    h_bar: &[f64],
    b: &[f64],
    lambda: &[f64],
    (q, m): (usize, usize),
) -> Vec<f64> {
    let mut x = mul(h_mo, (m, m), false, h_bar, m);
    for col in 0..m {
        for row in 0..m {
            let mut sum = 0.0;
            for z in 0..m {
                let (rz, zc) = (q * (row + m * z), q * (z + m * col));
                sum += (0..q).map(|k| b[rz + k] * lambda[zc + k]).sum::<f64>();
            }
            x[row + m * col] = 2.0 * (x[row + m * col] + sum);
        }
    }
    x
}

/// Φ^C at `(A, B)` onto the sum over the splits, `(A n + B) n + C`.
fn scatter(into: &mut [f64], phi: &[f64], at: usize, nx: usize) {
    for a in 0..nx {
        for b in 0..nx {
            let v = phi[a * nx + b];
            into[(a * nx + b) * nx + at] += v;
            into[(a * nx + at) * nx + b] += v;
            into[(at * nx + a) * nx + b] += v;
        }
    }
}

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared<Runs>) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.water.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.water.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// What the probe leaves: the device's S over the two runs, the single
/// builds' sum, and at zero first-order adjoints the device's and each
/// coordinate's Φ at e^{±hκ^C} a e^{∓hκ^C}.
/// The runs the probe takes, the bus's extra.
type Runs = Vec<Range<usize>>;

#[derive(Default)]
struct Got {
    /// 3 n_atom.
    nx: usize,
    device: Vec<f64>,
    single: Vec<f64>,
    one_index: Vec<f64>,
    sides: Vec<(usize, [Vec<f64>; 2])>,
}

struct Probed {
    spans: Option<adjoint_xy::Spans>,
    /// C, h, the metric, M¹, h_MO, B_MO, h̄, Λ, the first-order h̄^C and
    /// Λ^C, κ^C, and the piece's scratch.
    bufs: [DeviceBuf<f64>; 12],
    end: Option<PinnedBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<Probed, Runs>> for Probe {
    const NAME: &'static str = "skeleton_second";
    type Output = Probed;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<Probed, Runs>) -> &Slot<Probed> {
        &bus.probe
    }

    fn placement(_: &Shared<Runs>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Runs>, gpus: usize, on: &mut Demands<'_, Run<Probed, Runs>, Self>) {
        let (device, pinned) = adjoint_xy::least(&s.dims, &s.aux, s.water.n_mo, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Runs>, budget: &Budget<'_>) -> Result<Probed> {
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, s.water.n_mo);
        let atoms = s.water.molecule.natoms() as usize;
        let (nx, m2) = (3 * atoms, m * m);
        adjoint_xy::fits(&s.dims, &s.aux, m, budget.gpus(), None)?;
        let spans = adjoint_xy::Spans::new(&s.dims, atoms, m, atoms);
        budget.scratch(0, Kind::Device, spans.gpu0().0);
        budget.scratch(0, Kind::Pinned, spans.gpu0().1);
        let (need, pinned) = skeleton_second_scratch(&s.functional());
        water::lock_eri_and_every_gpu(budget);
        let lens = [
            n * m,
            n * n,
            q * q,
            3 * q * q,
            m2,
            q * m2,
            m2,
            q * m2,
            nx * m2,
            nx * q * m2,
            nx * m2,
            need,
        ];
        Ok(Probed {
            spans: Some(spans),
            bufs: lens.map(|len| budget.device(0, len)),
            end: Some(budget.pinned(0, pinned)),
            staging: Some(budget.pinned(0, nx * q * m2)),
            got: Got::default(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the inputs, the device's S, then each check's reference"
    )]
    fn compute(
        out: &mut Probed,
        view: &View<'_, Run<Probed, Runs>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, s.water.n_mo);
        let nx = 3 * s.water.molecule.natoms() as usize;
        let (m2, bq) = (m * m, q * m * m);
        let Probed {
            spans,
            bufs,
            end,
            staging,
            got,
        } = out;
        let [
            c_d,
            h_d,
            metric_d,
            m1_d,
            h_mo_d,
            b_mo_d,
            h_bar_d,
            lambda_d,
            first_h_d,
            first_l_d,
            kappa_d,
            scratch,
        ] = bufs;

        // The inputs: the point's integrals, then the seeded adjoints.
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let mut stage = staging.take().expect("the staging is home");
        for (host, device) in [
            (&s.water.c, &mut *c_d),
            (&s.water.h, &mut *h_d),
            (&s.metric, &mut *metric_d),
            (&m1, &mut *m1_d),
        ] {
            stage[..host.len()].copy_from_slice(host);
            stage = held.gpu(0).stream().upload(device, stage)?.sync()?;
        }
        let c = part(c_d, 0, n * m);
        let mut b = vec![f64::NAN; bq];
        manager.transform(&s.dims, &s.basis, held, (c, m), (c, m), (None, &mut b))?;
        let h_mo = mul(
            &s.water.c,
            (m, n),
            true,
            &mul(&s.water.h, (n, n), false, &s.water.c, m),
            m,
        );
        let [d0, d1] = TAKEN.directions;
        let h_bar = symmetric(&seeded(TAKEN.seed, m2), 1, m);
        let lambda = symmetric(&seeded(TAKEN.seed + 1, bq), q, m);
        let per = |seed: u64, len: usize, count: usize| -> Vec<f64> {
            (0..nx)
                .flat_map(|at| symmetric(&seeded(seed * 100 + at as u64, len), count, m))
                .collect()
        };
        let first_h = per(d0, m2, 1);
        let first_l = per(d0 + 1, bq, q);
        let kappa: Vec<f64> = (0..nx)
            .flat_map(|at| antisymmetric(d1 * 100 + at as u64, m))
            .collect();
        for (host, device) in [
            (&h_mo, &mut *h_mo_d),
            (&b, &mut *b_mo_d),
            (&h_bar, &mut *h_bar_d),
            (&lambda, &mut *lambda_d),
            (&first_h, &mut *first_h_d),
            (&first_l, &mut *first_l_d),
            (&kappa, &mut *kappa_d),
        ] {
            stage[..host.len()].copy_from_slice(host);
            stage = held.gpu(0).stream().upload(device, stage)?.sync()?;
        }
        *staging = Some(stage);

        got.nx = nx;
        let mut tenants = spans.take().expect("laid out once").carve(lease);
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.water.molecule);
        let (h_ao, metric) = (part(h_d, 0, n * n), part(metric_d, 0, q * q));
        let m1 = part(m1_d, 0, 3 * q * q);
        let (mut phi, mut density, mut weight, mut w) = (
            vec![f64::NAN; nx * nx],
            vec![f64::NAN; n * n],
            vec![f64::NAN; n * n],
            vec![f64::NAN; q * q],
        );

        // The device's S over the runs.
        let mut device = |tenants: &mut Tenants<'_>,
                          held: &mut Held<'_>,
                          (first_h, first_l): (&DeviceBuf<f64>, &DeviceBuf<f64>)|
         -> Result<Vec<f64>> {
            let mut sum = vec![0.0; nx * nx * nx];
            for run in s.extra.iter().cloned() {
                let (at, len) = (run.start, run.len());
                skeleton_second(
                    tenants,
                    &f,
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (c, h_ao),
                    (metric, m1),
                    ((&sx, &hx), &charges),
                    (part(h_mo_d, 0, m2), part(b_mo_d, 0, bq)),
                    (part(h_bar_d, 0, m2), part(lambda_d, 0, bq)),
                    run,
                    (
                        part(first_h, at * m2, len * m2),
                        part(first_l, at * bq, len * bq),
                    ),
                    part(kappa_d, at * m2, len * m2),
                    (&mut *end, &mut *scratch),
                    Skeleton {
                        phi: &mut phi,
                        density: &mut density,
                        weight: &mut weight,
                        w: &mut w,
                    },
                    &mut sum,
                )?;
            }
            Ok(sum)
        };
        got.device = device(&mut tenants, held, (first_h_d, first_l_d))?;

        // Φ whole at a host adjoint, X with it.
        let single = |tenants: &mut Tenants<'_>,
                      held: &mut Held<'_>,
                      (h_bar, lambda): (&[f64], &[f64])|
         -> Result<Vec<f64>> {
            let x = x_of(&h_mo, h_bar, &b, lambda, (q, m));
            let (mut phi, mut density, mut weight, mut w) = (
                vec![f64::NAN; nx * nx],
                vec![f64::NAN; n * n],
                vec![f64::NAN; n * n],
                vec![f64::NAN; q * q],
            );
            tenants.build(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                c,
                h_ao,
                (metric, m1),
                (&sx, &hx),
                &MoAdjoint {
                    h_bar,
                    lambda: ([None, None], lambda),
                    x: &x,
                },
                Skeleton {
                    phi: &mut phi,
                    density: &mut density,
                    weight: &mut weight,
                    w: &mut w,
                },
            )?;
            let terms = [
                kinetic_hessian(&s.basis, &density),
                potential_en_hessian(&s.basis, &charges, &density),
                overlap_hessian(&s.basis, &weight),
                metric_hessian(&s.aux, &w),
            ];
            Ok((0..nx * nx)
                .map(|at| phi[at] + terms.iter().map(|t| t[at]).sum::<f64>())
                .collect())
        };
        let mut sum = vec![0.0; nx * nx * nx];
        for at in s.extra.iter().flat_map(Clone::clone) {
            let k = &kappa[at * m2..(at + 1) * m2];
            let add = |first: &[f64], base: &[f64], count: usize| -> Vec<f64> {
                (first.iter().zip(commutator(k, base, (count, m))))
                    .map(|(a, b)| a + b)
                    .collect()
            };
            let hat_h = add(&first_h[at * m2..(at + 1) * m2], &h_bar, 1);
            let hat_l = add(&first_l[at * bq..(at + 1) * bq], &lambda, q);
            scatter(
                &mut sum,
                &single(&mut tenants, held, (&hat_h, &hat_l))?,
                at,
                nx,
            );
        }
        got.single = sum;

        // At zero first-order adjoints: the device's, and Φ at
        // e^{±hκ} a e^{∓hκ}.
        held.gpu(0).stream().zero(&mut *first_h_d)?;
        held.gpu(0).stream().zero(&mut *first_l_d)?;
        got.one_index = device(&mut tenants, held, (first_h_d, first_l_d))?;
        for at in s.extra.iter().flat_map(Clone::clone) {
            let k = &kappa[at * m2..(at + 1) * m2];
            let mut side = |sign: f64| -> Result<Vec<f64>> {
                let u = exponential(k, sign * TAKEN.h, m);
                let turned_h = sandwich(&u, &h_bar, &u, (1, m));
                let turned_l = sandwich(&u, &lambda, &u, (q, m));
                single(&mut tenants, held, (&turned_h, &turned_l))
            };
            let sides = [side(1.0)?, side(-1.0)?];
            got.sides.push((at, sides));
        }
        Ok(())
    }

    fn load(
        _: &mut Probed,
        _: &View<'_, Run<Probed, Runs>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Probed,
        _: &View<'_, Run<Probed, Runs>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// The worst miss of `got` from `want`, of `want`'s largest element.
fn miss(got: &[f64], want: &[f64]) -> f64 {
    let off = (got.iter().zip(want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    off / largest(want)
}

/// Check (a) over `runs`: S against the single builds within 1e-12, and
/// at zero first-order adjoints against the difference of Φ along the
/// rotated adjoint within 1e-7 (the module's doc).
fn against_the_builds_and_the_difference(runs: &[Range<usize>]) {
    let plan = water::run_on(point::water(), point::BASES, Probe, runs.to_vec());
    let got = &plan.output(Probe).got;
    let nx = got.nx;
    let mut difference = vec![0.0; nx * nx * nx];
    for (at, [plus, minus]) in &got.sides {
        let h = TAKEN.h;
        let phi: Vec<f64> = (plus.iter().zip(minus))
            .map(|(p, m)| (p - m) / (2.0 * h))
            .collect();
        scatter(&mut difference, &phi, *at, nx);
    }
    let (same, one_index) = (
        miss(&got.device, &got.single),
        miss(&got.one_index, &difference),
    );
    println!(
        "runs {runs:?}: max |S| {:.6e}, against the single builds {same:.3e}; max |one-index| \
         {:.6e}, against the difference {one_index:.3e}",
        largest(&got.single),
        largest(&difference)
    );
    assert!(same <= SAME, "S misses the single builds by {same:e}");
    assert!(
        one_index <= DIFFERENCE,
        "the one-index term misses the difference by {one_index:e}"
    );
}

/// Check (a) over every coordinate, in two runs.
///
/// Slow: `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_over_every_coordinate_is_the_single_builds_and_the_rotations_difference() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    against_the_builds_and_the_difference(&EVERY);
}

/// Check (a) over two coordinates of different atoms, a run each.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference() {
    against_the_builds_and_the_difference(&TWO);
}
