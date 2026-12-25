//! `fb_mcscf::nevpt2::hessian_product::qd_uniform_adjoint_tangent` on GPU 0
//! (tier 4, `docs/nevpt2_hessian.md`, "The Hessian-vector product";
//! `docs/nevpt2.md`, "The uniform perturber space"): the QD body's tangent
//! of E\[W\]'s adjoint over the uniform pairs, its walk
//! `pc_effective_hamiltonian_uniform_adjoint` and its second order
//! `pc_effective_hamiltonian_uniform_hvp` over `uniform_class_walk`'s
//! base walks at the point (h = diag of `active_hamiltonian`'s, their
//! report on, h̄ the sum of what they laid), at `qd_nevpt2/`'s and
//! `qd_nevpt2_uniform/`'s `h2o_skew_cation_sto3g_sa3`, the open-shell
//! water cation SA-3, CAS(4,4) at N_α = 3, N_β = 2, STO-3G, at equal
//! weights and a seeded symmetric W of trace 1. The point is
//! `nevpt2_qd_uniform_adjoint_device.rs`'s: the golden MO blocks with h
//! and B seeded around them, then the roots turned within their span so
//! that the model space's Hamiltonian h is diagonal (at equal weights the
//! builders do not move), as the product takes it at the CASCI roots.
//!
//! **The directions.** The product takes h's off-diagonal as zero along a
//! direction (it takes no turning frame's tangent), so each direction is
//! a combination of seeded ones, ḣ and each Ḃ_L symmetric and unit, each
//! ċ_r a unit vector of the roots' spin orthogonal to every root, whose
//! three ḣ_rs, r < s, cancel: h_rs is of degree four along a line, so
//! its five-point difference is its tangent but for rounding, which the
//! run prints. Two such directions, from five seeded ones.
//!
//! - **(a) Each of the body's ḣ̄, Λ̇ and raw ẏ against the five-point
//!   difference of `qd_adjoint_uniform_streamed`'s h̄, Λ and raw ȳ** over
//!   `pc_effective_hamiltonian_uniform_adjoint` at the same W along
//!   (h + t ḣ, B + t Ḃ, c + t ċ), each element within `DIFFERENCE` of its
//!   output's largest differenced element: the bar
//!   `nevpt2_qd_hessian_product_fd_device.rs` holds a QD product to, the
//!   stencil's truncation `h⁴ A⁽⁵⁾ / 30` and rounding `~ ε |A| / h` under
//!   it at `STEP`, the uniform E\[W\] test's step; the run prints each
//!   output's miss at 2h beside it, the truncation's measure. Every
//!   class's dropped count is the point's at every stencil point
//!   (asserted).
//! - **The base adjoint** the body returns is the streamed one's at the
//!   point, each output within `SAME` of its largest element, and its
//!   elements the walk's.
//!
//! The difference is taken in the case, one evaluation a stencil point on
//! a STO-3G cation, seconds: nothing is displaced but the functional's
//! parameters.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::cell::RefCell;

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::hessian_product::{
    qd_uniform_adjoint_tangent, qd_uniform_adjoint_tangent_scratch,
};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc;
use fb_mcscf::nevpt2::pc_adjoint::{Held, HeldPool, uniform_adjoint_scratch, uniform_class_walk};
use fb_mcscf::nevpt2::qd_adjoint::{
    QdAdjoint, active_hamiltonian, arrays_len, builders, pc_effective_hamiltonian_uniform_adjoint,
    qd_adjoint_uniform_streamed, streamed_lens, uniform_streamed_scratch,
};
use fb_mcscf::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_uniform_hvp, pc_effective_hamiltonian_uniform_hvp_pool,
    pc_effective_hamiltonian_uniform_hvp_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::nevpt2::tangent::qd_uniform_outputs_len;

use crate::common::qd_point::{case_dir, ledger, must};
use crate::common::{fd, spin_square};
use fb_core_gpu::testing::{download, upload};

/// The open-shell cation SA-3.
const CASE: &str = "h2o_skew_cation_sto3g_sa3";
/// Its active electrons of each spin.
const SPINS: (usize, usize) = (3, 2);
/// The seed of h's and B's seeded parts, W and the directions.
const SEED: u64 = 4883;
/// h's coupling off its diagonal blocks (`nevpt2_qd_uniform_adjoint_device.rs`'s).
const COUPLING: f64 = 5e-2;
/// PC's floor, of S's largest eigenvalue (`nevpt2_qd_uniform_adjoint_device.rs`'s).
const FLOOR: f64 = 1e-8;
/// Every walk at its whole extent.
const BATCH: Batch = Batch::Width(0);
/// The stencil's step, the uniform E\[W\] test's.
const STEP: f64 = 3.125e-5;
/// An element against the difference, of its output's largest.
const DIFFERENCE: f64 = 1e-7;
/// The body's base adjoint against the streamed one's, of its output's
/// largest element: the same arithmetic in another order.
const SAME: f64 = 1e-10;
/// The seeded directions combined into the two taken.
const SEEDED: usize = 5;

/// h̄, Λ and ȳ.
type Adjoint = (Vec<f64>, Vec<f64>, Vec<f64>);

/// `n` seeded numbers of unit norm.
fn unit(seed: u64, n: usize) -> Vec<f64> {
    fd::direction(seed, n)
}

/// `x` symmetrized as an `m × m` matrix over its last `q` axis.
fn symmetric(x: &[f64], m: usize, q: usize) -> Vec<f64> {
    (0..m * m * q)
        .map(|k| {
            let (pq, l) = (k / q, k % q);
            0.5 * (x[k] + x[((pq % m) * m + pq / m) * q + l])
        })
        .collect()
}

/// The point's (h, B): the golden blocks and orbital energies, seeded
/// where the golden commits nothing (`nevpt2_qd_uniform_adjoint_device.rs`'s).
fn point(c: &Counts) -> (Vec<f64>, Vec<f64>) {
    let dir = case_dir(CASE);
    let (nc, a, nv, q) = (c.core, c.act, c.virt, c.aux);
    let m = nc + a + nv;
    let mut b = vec![0.0; m * m * q];
    for (block, x0, y0) in [
        ("B_aa", nc, nc),
        ("B_ca", 0, nc),
        ("B_va", nc + a, nc),
        ("B_cv", 0, nc + a),
    ] {
        let (shape, data) = must(&dir, block);
        let (nx, ny) = (shape[1], shape[2]);
        for l in 0..q {
            for x in 0..nx {
                for y in 0..ny {
                    let v = data[(l * nx + x) * ny + y];
                    b[((x0 + x) * m + y0 + y) * q + l] = v;
                    b[((y0 + y) * m + x0 + x) * q + l] = v;
                }
            }
        }
    }
    let aa = must(&dir, "B_aa").1;
    let rms = (aa.iter().map(|v| v * v).sum::<f64>() / aa.len() as f64).sqrt();
    for (seed, (x0, nx)) in [(SEED + 1, (0, nc)), (SEED + 2, (nc + a, nv))] {
        let r = unit(seed, nx * nx * q);
        let scale = rms * ((nx * nx * q) as f64).sqrt();
        for x in 0..nx {
            for y in 0..nx {
                for l in 0..q {
                    let v = 0.5 * scale * (r[(x * nx + y) * q + l] + r[(y * nx + x) * q + l]);
                    b[((x0 + x) * m + x0 + y) * q + l] = v;
                }
            }
        }
    }
    let (e_core, e_virt, h1e) = (
        must(&dir, "e_core").1,
        must(&dir, "e_virt").1,
        must(&dir, "h1e").1,
    );
    let weights = must(&dir, "weights").1;
    let n = weights.len();
    let gamma: Vec<f64> = (0..a * a)
        .map(|k| {
            (0..n)
                .map(|r| weights[r] * must(&dir.join(format!("pair_{r}_{r}")), "dm1").1[k])
                .sum()
        })
        .collect();
    let eri = |p: usize, r: usize, s: usize, t: usize| -> f64 {
        (0..q)
            .map(|l| b[(p * m + r) * q + l] * b[(s * m + t) * q + l])
            .sum()
    };
    let core = |p: usize, r: usize| -> f64 {
        (0..nc)
            .map(|i| 2.0 * eri(p, r, i, i) - eri(p, i, i, r))
            .sum()
    };
    let active = |p: usize, r: usize| -> f64 {
        (0..a * a)
            .map(|tu| {
                let (t, u) = (nc + tu / a, nc + tu % a);
                gamma[tu] * (eri(p, r, t, u) - 0.5 * eri(p, t, u, r))
            })
            .sum()
    };
    let off = symmetric(&unit(SEED + 3, m * m), m, 1);
    let h = (0..m * m)
        .map(|k| {
            let (p, r) = (k / m, k % m);
            let space = |o: usize| usize::from(o >= nc) + usize::from(o >= nc + a);
            match (space(p), space(r)) {
                (0, 0) if p == r => e_core[p] - core(p, p) - active(p, p),
                (1, 1) => {
                    let mean = 0.5 * (h1e[(p - nc) * a + r - nc] + h1e[(r - nc) * a + p - nc]);
                    mean - core(p, r)
                }
                (2, 2) if p == r => e_virt[p - nc - a] - core(p, p) - active(p, p),
                (x, y) if x == y => 0.0,
                _ => COUPLING * off[k],
            }
        })
        .collect();
    (h, b)
}

/// A seeded direction of each root: one of the roots' spin (the
/// doublet's projector against the quartet), orthogonal to every root,
/// unit.
fn ci_direction(sets: (&StringSet, &StringSet), roots: &[f64], n: usize, seed: u64) -> Vec<f64> {
    let dim = roots.len() / n;
    let (alpha, beta) = sets;
    (0..n)
        .flat_map(|r| {
            let raw = unit(seed + r as u64, dim);
            // S² at S_z = 1/2 is `spin_square`'s plus 3/4.
            let s = spin_square(alpha, beta, &raw);
            let mut d: Vec<f64> = raw
                .iter()
                .zip(&s)
                .map(|(x, s)| (15.0 * x - 4.0 * (s + 0.75 * x)) / 12.0)
                .collect();
            for c in roots.chunks(dim) {
                let dot: f64 = c.iter().zip(&d).map(|(x, y)| x * y).sum();
                for (x, y) in d.iter_mut().zip(c) {
                    *x -= dot * y;
                }
            }
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            d.into_iter().map(move |x| x / norm)
        })
        .collect()
}

/// A seeded symmetric W of trace 1.
fn model_w(n: usize) -> Vec<f64> {
    let w = symmetric(&unit(SEED + 6, n * n), n, 1);
    let shift = (1.0 - (0..n).map(|k| w[k * (n + 1)]).sum::<f64>()) / n as f64;
    (0..n * n)
        .map(|k| w[k] + if k % (n + 1) == 0 { shift } else { 0.0 })
        .collect()
}

/// The eigenvectors of the symmetric `n × n` `h` by cyclic Jacobi, column
/// k at `[r n + k]`.
fn eigenvectors(h: &[f64], n: usize) -> Vec<f64> {
    let mut a = h.to_vec();
    let mut v: Vec<f64> = (0..n * n)
        .map(|k| f64::from(u8::from(k / n == k % n)))
        .collect();
    for _ in 0..64 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q].abs() < 1e-300 {
                    continue;
                }
                let theta = 0.5 * (2.0 * a[p * n + q]).atan2(a[q * n + q] - a[p * n + p]);
                let (s, c) = theta.sin_cos();
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
        }
    }
    v
}

/// The device copy of `set` in `table`, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// A finished ledger on GPU 0 whose one step holds `device`'s bytes.
fn tables(device: &Layout) -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let tables = Ledger::new(caps, Backing::Real, vec![0], false);
    tables
        .budget("tables")
        .scratch(0, Kind::Device, device.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    tables
}

/// syevd's work at every order up to `roots` times the largest basis.
fn lwork(gpu: &GpuResources, c: &Counts, roots: usize) -> usize {
    let top = roots * c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The largest `|x|`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// The largest `|x − y|`.
fn worst(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

/// Zeroed bar sets over `pairs`, a set a pair at its inputs' lengths,
/// handed to `run`.
fn with_bars<R>(
    budget: &Budget<'_>,
    stream: &Stream,
    pairs: &[EnergyInputs<'_>],
    run: impl FnOnce(&mut [EnergyBars<'_>]) -> R,
) -> R {
    let mut bufs: Vec<(Vec<DeviceBuf<f64>>, [usize; 10])> = pairs
        .iter()
        .map(|p| {
            let lens = [
                p.h1e.len(),
                p.h2e.len(),
                p.h1e_v_sr.len(),
                p.h1e_v_si.len(),
                p.h1e_v_sir.len(),
                p.dm1.len(),
                p.dm2.len(),
                p.dm3.len(),
                p.f3ca.len(),
                p.f3ac.len(),
            ];
            let bufs = lens
                .iter()
                .map(|&l| upload(budget, 0, stream, &vec![0.0; l.max(1)]).unwrap())
                .collect();
            (bufs, lens)
        })
        .collect();
    let mut energies: Vec<(Vec<f64>, Vec<f64>)> = pairs
        .iter()
        .map(|p| (vec![0.0; p.e_core.len()], vec![0.0; p.e_virt.len()]))
        .collect();
    let mut bars: Vec<EnergyBars<'_>> = bufs
        .iter_mut()
        .zip(energies.iter_mut())
        .map(|((bufs, lens), (e_core, e_virt))| {
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                unreachable!()
            };
            EnergyBars {
                h1e: part_mut(h1e, 0, lens[0]),
                h2e: part_mut(h2e, 0, lens[1]),
                h1e_v_sr: part_mut(sr, 0, lens[2]),
                h1e_v_si: part_mut(si, 0, lens[3]),
                h1e_v_sir: part_mut(sir, 0, lens[4]),
                dm1: part_mut(dm1, 0, lens[5]),
                dm2: part_mut(dm2, 0, lens[6]),
                dm3: part_mut(dm3, 0, lens[7]),
                f3ca: part_mut(f3ca, 0, lens[8]),
                f3ac: part_mut(f3ac, 0, lens[9]),
                e_core,
                e_virt,
            }
        })
        .collect();
    run(&mut bars)
}

/// Slow: `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the point, its directions, the body, the streamed adjoint and the stencil, in order"
)]
fn the_uniform_qd_body_is_the_difference_of_the_uniform_adjoint() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    fb_ci::check_library().unwrap();
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    let dir = case_dir(CASE);
    let (aa, _) = must(&dir, "B_aa");
    let (cv, _) = must(&dir, "B_cv");
    let counts = Counts {
        aux: aa[0],
        core: cv[1],
        act: aa[1],
        virt: cv[2],
    };
    let weights = must(&dir, "weights").1;
    let n = weights.len();
    let (n_alpha, n_beta) = SPINS;
    let f = Functional {
        counts,
        frozen: 0,
        electrons: n_alpha + n_beta,
        tile_bytes: TILE_BYTES,
    };
    let (alpha, beta) = (
        StringSet::new(counts.act, n_alpha).unwrap(),
        StringSet::new(counts.act, n_beta).unwrap(),
    );
    let mut layout = Layout::new();
    let spans = (
        layout.span(DeviceStringSet::staging_len(&alpha)),
        layout.span(DeviceStringSet::staging_len(&beta)),
    );
    let table = tables(&layout);
    let lease = table.lease("tables");
    let da = strings(&budget, stream, lease.device(0, spans.0), &alpha);
    let db = strings(&budget, stream, lease.device(0, spans.1), &beta);
    let sets = (&da, &db);
    let n_det = alpha.count() * beta.count();
    let (m, q, a) = (f.n_mo(), counts.aux, counts.act);
    let (m2, bq, ny) = (m * m, m * m * q, n * n_det);
    let lwork = lwork(&gpu, &counts, n);
    let w = model_w(n);
    let (h, b) = point(&counts);

    // The model space's h whole at (h, B, c), `active_hamiltonian`'s.
    let model = |h: &[f64], b: &[f64], c: &[f64]| -> Vec<f64> {
        let (dev, pinned) = f.builders_scratch(n_det).unwrap();
        let mut scratch = budget.device::<f64>(0, dev);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(a.pow(4))));
        let at: [DeviceBuf<f64>; 3] = [h, b, c].map(|x| upload(&budget, 0, stream, x).unwrap());
        let mut arrays = budget.device::<f64>(0, arrays_len(&f, n).0);
        let qd = builders(
            &gpu,
            &f,
            &weights,
            (part(&at[0], 0, m2), part(&at[1], 0, bq)),
            sets,
            (&part(&at[2], 0, ny), Parity::None),
            &mut arrays,
            &mut host,
            &mut scratch,
        )
        .unwrap();
        active_hamiltonian(&gpu, &qd.pairs(), &mut host).unwrap()
    };

    // The roots turned within their span to diagonalize h.
    let golden = must(&dir, "ci").1;
    assert_eq!(golden.len(), ny, "one CASCI vector a root");
    let v = eigenvectors(&model(&h, &b, &golden), n);
    let c: Vec<f64> = (0..ny)
        .map(|k| {
            let (r, i) = (k / n_det, k % n_det);
            (0..n).map(|s| v[s * n + r] * golden[s * n_det + i]).sum()
        })
        .collect();
    let at_h = model(&h, &b, &c);
    let off = |x: &[f64]| -> Vec<f64> {
        (0..n)
            .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
            .map(|(r, s)| x[r * n + s])
            .collect()
    };
    println!(
        "h at the turned roots: diagonal {:?}, off it at most {:.3e}",
        (0..n).map(|r| at_h[r * (n + 1)]).collect::<Vec<_>>(),
        largest(&off(&at_h))
    );

    // Seeded directions, and two combinations whose ḣ_rs, r < s, cancel.
    let seeded: Vec<[Vec<f64>; 3]> = (0..SEEDED as u64)
        .map(|k| {
            [
                symmetric(&unit(SEED + 20 + 3 * k, m2), m, 1),
                symmetric(&unit(SEED + 21 + 3 * k, bq), m, q),
                ci_direction((&alpha, &beta), &c, n, SEED + 100 + 10 * k),
            ]
        })
        .collect();
    let moved = |x: &[f64], d: &[f64], t: f64| -> Vec<f64> {
        x.iter().zip(d).map(|(x, y)| x + t * y).collect()
    };
    let h_dots: Vec<Vec<f64>> = seeded
        .iter()
        .map(|[hd, bd, cd]| {
            let e = |t: f64| {
                off(&model(
                    &moved(&h, hd, t),
                    &moved(&b, bd, t),
                    &moved(&c, cd, t),
                ))
            };
            let (e0, e1, e2, e3) = (e(-2.0 * STEP), e(-STEP), e(STEP), e(2.0 * STEP));
            (0..e0.len())
                .map(|k| (e0[k] - 8.0 * e1[k] + 8.0 * e2[k] - e3[k]) / (12.0 * STEP))
                .collect()
        })
        .collect();
    // The null vector of the 3 × 4 matrix of ḣ_rs over four seeded
    // directions, by cofactors.
    let det3 = |x: [[f64; 3]; 3]| -> f64 {
        x[0][0] * (x[1][1] * x[2][2] - x[1][2] * x[2][1])
            - x[0][1] * (x[1][0] * x[2][2] - x[1][2] * x[2][0])
            + x[0][2] * (x[1][0] * x[2][1] - x[1][1] * x[2][0])
    };
    let combined: Vec<[Vec<f64>; 3]> = [[0, 1, 2, 3], [0, 1, 2, 4]]
        .iter()
        .map(|cols| {
            let alpha: Vec<f64> = (0..4)
                .map(|j| {
                    let rest: Vec<usize> = (0..4).filter(|&i| i != j).map(|i| cols[i]).collect();
                    let minor = [0, 1, 2].map(|r| [0, 1, 2].map(|i| h_dots[rest[i]][r]));
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    sign * det3(minor)
                })
                .collect();
            let norm = alpha.iter().map(|x| x * x).sum::<f64>().sqrt();
            [0, 1, 2].map(|part_of| {
                let len = seeded[0][part_of].len();
                (0..len)
                    .map(|i| {
                        (0..4)
                            .map(|j| alpha[j] / norm * seeded[cols[j]][part_of][i])
                            .sum()
                    })
                    .collect()
            })
        })
        .collect();
    for (k, [hd, bd, cd]) in combined.iter().enumerate() {
        let e = |t: f64| {
            off(&model(
                &moved(&h, hd, t),
                &moved(&b, bd, t),
                &moved(&c, cd, t),
            ))
        };
        let (e0, e1, e2, e3) = (e(-2.0 * STEP), e(-STEP), e(STEP), e(2.0 * STEP));
        let rate: Vec<f64> = (0..e0.len())
            .map(|i| (e0[i] - 8.0 * e1[i] + 8.0 * e2[i] - e3[i]) / (12.0 * STEP))
            .collect();
        let scale = h_dots.iter().fold(0.0_f64, |s, x| s.max(largest(x)));
        println!(
            "direction {k}: ḣ off the diagonal {:.3e}, of the seeded ones' {scale:.3e}",
            largest(&rate)
        );
    }

    // The streamed adjoint at W at (h, B, c): its elements, h̄, Λ and ȳ.
    let (walk_dev, walk_pinned) = uniform_adjoint_scratch(&counts, n, BATCH, lwork).unwrap();
    let (hvp_dev, hvp_pinned) =
        pc_effective_hamiltonian_uniform_hvp_scratch(&counts, n, BATCH, lwork).unwrap();
    let streamed = |h: &[f64], b: &[f64], c: &[f64]| -> Result<(Vec<pc::ClassEnergies>, Adjoint)> {
        let (dev, pinned) =
            uniform_streamed_scratch(&f, n, (n_det, Parity::None), (walk_dev, walk_pinned))?;
        let slot = fb_mcscf::nevpt2::integrals::streamed_scratch(&counts, f.tile_bytes);
        let (qa, qb) = streamed_lens(&f, n);
        let at_dev: [DeviceBuf<f64>; 2] = [h, c].map(|x| upload(&budget, 0, stream, x).unwrap());
        let mut b_end = Some(budget.pinned::<f64>(0, bq));
        b_end.as_mut().unwrap()[..bq].copy_from_slice(b);
        let mut arrays = budget.device::<f64>(0, qa);
        let mut bars = budget.device::<f64>(0, qb);
        let mut h_bar = budget.device::<f64>(0, m2);
        let mut y = budget.device::<f64>(0, ny);
        let mut lambda = vec![0.0; bq];
        let mut stage = budget.device::<f64>(0, 4 * slot);
        let mut ends = [
            Some(budget.pinned::<f64>(0, slot)),
            Some(budget.pinned::<f64>(0, slot)),
        ];
        let [end, bars_end] = &mut ends;
        let mut host = Some(budget.pinned::<f64>(0, pinned));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let mut info = budget.device::<i32>(0, 1);
        let mut scratch = budget.device::<f64>(0, dev);
        let got: QdAdjoint<Vec<pc::ClassEnergies>> = qd_adjoint_uniform_streamed(
            &gpu,
            &f,
            &weights,
            (part(&at_dev[0], 0, m2), &mut b_end),
            sets,
            (&part(&at_dev[1], 0, ny), Parity::None),
            |_, pairs, source, bars, target, host, scratch| {
                pc_effective_hamiltonian_uniform_adjoint(
                    &gpu,
                    &counts,
                    source,
                    pairs,
                    &w,
                    BATCH,
                    FLOOR,
                    bars,
                    target,
                    (host, &mut host_info),
                    scratch,
                    &mut info,
                )
            },
            (&mut arrays, &mut bars),
            (&mut h_bar, &mut lambda[..], &mut y),
            &mut host,
            (&mut part_mut(&mut stage, 0, 4 * slot), [end, bars_end]),
            &mut scratch,
        )?;
        let h_bar = download(&budget, 0, stream, &part(&h_bar, 0, m2)).unwrap();
        let y = download(&budget, 0, stream, &part(&y, 0, ny)).unwrap();
        Ok((got.walked, (h_bar, lambda, y)))
    };
    let dropped = |e: &[pc::ClassEnergies]| -> Vec<usize> {
        e.iter()
            .flat_map(|x| x.classes.iter().map(|k| k.dropped))
            .collect()
    };

    // The body along both directions.
    let count = combined.len();
    let joined = |k: usize| -> Vec<f64> { combined.iter().flat_map(|d| d[k].clone()).collect() };
    let dirs: [DeviceBuf<f64>; 3] =
        [joined(0), joined(1), joined(2)].map(|x| upload(&budget, 0, stream, &x).unwrap());
    let at_dev: [DeviceBuf<f64>; 3] =
        [&h[..], &b[..], &c[..]].map(|x| upload(&budget, 0, stream, x).unwrap());
    let walks = (
        walk_dev.max(hvp_dev),
        walk_pinned.max(hvp_pinned).max(a.pow(4)),
    );
    let (dev, pinned) = qd_uniform_adjoint_tangent_scratch(&f, n, n_det, walks).unwrap();
    let outputs = qd_uniform_outputs_len(&f, n);
    let bars_len = arrays_len(&f, n).1;
    let mut value = budget.device::<f64>(0, outputs);
    let mut tangents = budget.device::<f64>(0, count * outputs);
    let mut bars = budget.device::<f64>(0, bars_len);
    let mut bar_dot = budget.device::<f64>(0, bars_len);
    let mut adjoint: [DeviceBuf<f64>; 3] = [m2, bq, ny].map(|l| budget.device::<f64>(0, l));
    let mut product: [DeviceBuf<f64>; 3] = [m2, bq, ny].map(|l| budget.device::<f64>(0, count * l));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(walks.1)));
    let mut scratch = budget.device::<f64>(0, dev);
    let slabs: Vec<usize> = pc_effective_hamiltonian_uniform_hvp_pool(&counts, n).collect();
    let pool = HeldPool::new(slabs.iter().map(|&len| budget.heap::<f64>(len)).collect());
    let mut infos: [DeviceBuf<i32>; 2] = [0, 1].map(|_| budget.device::<i32>(0, 1));
    let mut host_infos = [
        Some(budget.pinned::<i32>(0, 1)),
        Some(budget.pinned::<i32>(0, 1)),
    ];
    let [walk_info, hvp_info] = &mut infos;
    let [walk_host_info, hvp_host_info] = &mut host_infos;
    let based: RefCell<Option<(Vec<Held>, Vec<f64>)>> = RefCell::new(None);
    let (base, reports, _) = {
        let [h_bar, lambda, y] = &mut adjoint;
        let [h_t, lambda_t, y_t] = &mut product;
        qd_uniform_adjoint_tangent(
            &gpu,
            &f,
            &weights,
            (part(&at_dev[0], 0, m2), part(&at_dev[1], 0, bq)),
            sets,
            &part(&at_dev[2], 0, ny),
            (
                part(&dirs[0], 0, count * m2),
                part(&dirs[1], 0, count * bq),
                part(&dirs[2], 0, count * ny),
                None,
            ),
            (
                |qd, pairs, bars, (lambda, frozen), host, scratch| {
                    // The base walks at h = diag of h whole, their report
                    // on, into bars of their own; then the walk.
                    let whole = active_hamiltonian(&gpu, pairs, host)?;
                    let diag: Vec<f64> = (0..n * n)
                        .map(|k| if k % (n + 1) == 0 { whole[k] } else { 0.0 })
                        .collect();
                    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
                    let mut h_bar = vec![0.0; n * n];
                    let mut spare = upload(&budget, 0, stream, &vec![0.0; bq]).unwrap();
                    let held = with_bars(&budget, stream, pairs, |own| {
                        Class::ALL
                            .iter()
                            .map(|&class| {
                                if class == Class::Sijrs {
                                    return Ok(Held::default());
                                }
                                uniform_class_walk(
                                    &gpu,
                                    class,
                                    &counts,
                                    &qd.blocks(),
                                    &refs,
                                    (&diag, &w),
                                    (BATCH, FLOOR),
                                    (None, true),
                                    own,
                                    &mut h_bar,
                                    (&mut part_mut(&mut spare, 0, bq), 0),
                                    (&mut *host, &mut *walk_host_info),
                                    &mut *scratch,
                                    &mut *walk_info,
                                )
                                .map(|(_, held)| held)
                            })
                            .collect::<Result<Vec<Held>>>()
                    })?;
                    *based.borrow_mut() = Some((held, h_bar));
                    pc_effective_hamiltonian_uniform_adjoint(
                        &gpu,
                        &counts,
                        &qd.blocks(),
                        pairs,
                        &w,
                        BATCH,
                        FLOOR,
                        bars,
                        (lambda, frozen),
                        (host, &mut *walk_host_info),
                        scratch,
                        &mut *walk_info,
                    )
                },
                |(x, x_pairs), (dot, dot_pairs), bars, (lambda, frozen), host, scratch| {
                    let based = based.borrow();
                    let (held, h_bar) = based.as_ref().expect("the walk ran first");
                    let dot_blocks = dot.blocks();
                    pc_effective_hamiltonian_uniform_hvp(
                        &gpu,
                        &counts,
                        &x.blocks(),
                        x_pairs,
                        &w,
                        (BATCH, FLOOR),
                        (held, h_bar, &pool),
                        &[(&dot_blocks, dot_pairs)],
                        bars,
                        (std::slice::from_mut(lambda), frozen),
                        (host, &mut *hvp_host_info),
                        (scratch, &mut *hvp_info),
                    )
                },
            ),
            (&mut value, &mut tangents, &mut bars, &mut bar_dot),
            (h_bar, lambda, y),
            (h_t, lambda_t, y_t),
            &mut host,
            &mut scratch,
        )
        .unwrap()
    };
    assert_eq!(reports.len(), count, "a report a direction");
    assert_eq!(pool.free(), slabs.len(), "every slab is back in the pool");
    let got: Vec<Vec<f64>> = (0..3)
        .map(|k| download(&budget, 0, stream, &part(&adjoint[k], 0, [m2, bq, ny][k])).unwrap())
        .collect();
    let tangent: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let l = [m2, bq, ny][k];
            download(&budget, 0, stream, &part(&product[k], 0, count * l)).unwrap()
        })
        .collect();
    drop((value, tangents, bars, bar_dot, scratch, host));

    // The base adjoint against the streamed one's at the point.
    let (elements, at_point) = streamed(&h, &b, &c).unwrap();
    let names = ["h̄", "Λ", "ȳ"];
    let theirs = [&at_point.0, &at_point.1, &at_point.2];
    for (k, name) in names.iter().enumerate() {
        let miss = worst(&got[k], theirs[k]);
        println!("the base {name}: off the streamed one's by {miss:.3e}");
        assert!(
            miss <= SAME * largest(theirs[k]),
            "the base {name} misses the streamed adjoint's by {miss:.3e}, over {SAME:e} of its \
             largest {:.3e}",
            largest(theirs[k])
        );
    }
    for (mine, theirs) in base.walked.iter().zip(&elements) {
        assert!(
            (mine.total - theirs.total).abs() <= SAME * theirs.total.abs().max(1e-300),
            "the base's elements are the walk's"
        );
    }

    // (a) Each direction's tangent against the five-point difference.
    let point_dropped = dropped(&elements);
    for (d, [hd, bd, cd]) in combined.iter().enumerate() {
        let along = |t: f64| -> Adjoint {
            let (e, adjoint) =
                streamed(&moved(&h, hd, t), &moved(&b, bd, t), &moved(&c, cd, t)).unwrap();
            assert_eq!(
                dropped(&e),
                point_dropped,
                "direction {d}: the point at {t:e} drops other modes than the point"
            );
            adjoint
        };
        let stencil: Vec<Adjoint> = [-2.0, -1.0, 1.0, 2.0, -4.0, -2.0, 2.0, 4.0]
            .iter()
            .map(|&k| along(k * STEP))
            .collect();
        for (k, name) in names.iter().enumerate() {
            let of = |s: &Adjoint| -> Vec<f64> { [&s.0, &s.1, &s.2][k].clone() };
            let five = |o: usize, step: f64| -> Vec<f64> {
                let (e0, e1, e2, e3) = (
                    of(&stencil[o]),
                    of(&stencil[o + 1]),
                    of(&stencil[o + 2]),
                    of(&stencil[o + 3]),
                );
                (0..e0.len())
                    .map(|i| (e0[i] - 8.0 * e1[i] + 8.0 * e2[i] - e3[i]) / (12.0 * step))
                    .collect()
            };
            let (diff, coarse) = (five(0, STEP), five(4, 2.0 * STEP));
            let l = [m2, bq, ny][k];
            let mine = &tangent[k][d * l..(d + 1) * l];
            let (miss, scale) = (worst(mine, &diff), largest(&diff));
            println!(
                "direction {d}: {name}'s tangent, largest {scale:.3e}, misses the difference by \
                 {miss:.3e} ({:.3e} of it), at 2h by {:.3e}",
                miss / scale,
                worst(mine, &coarse)
            );
            assert!(
                miss <= DIFFERENCE * scale,
                "direction {d}: {name}'s tangent misses the five-point difference by {miss:.3e}, \
                 over {DIFFERENCE:e} of its largest element {scale:.3e}"
            );
        }
    }
}
