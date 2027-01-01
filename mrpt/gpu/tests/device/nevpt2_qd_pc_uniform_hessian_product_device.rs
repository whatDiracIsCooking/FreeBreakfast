//! `fb_mrpt::nevpt2::hessian_product::qd_pc_uniform_hessian_product` on
//! GPU 0 (tier 4, `docs/nevpt2_hessian.md`, "The Hessian-vector product",
//! "PC"; `docs/nevpt2.md`, "The uniform perturber space"): the uniform
//! PC-QD product of E\[W\] + Φ^SA in (h, B, {c_r}, w) at
//! `nevpt2_qd_uniform_tangent_device.rs`'s point (the open-shell water
//! cation SA-3, `qd_nevpt2/`'s `h2o_skew_cation_sto3g_sa3`, h and B seeded
//! around its golden blocks, the roots turned within their span so that
//! the model space's h is diagonal), at equal weights, a seeded symmetric
//! W of trace 1 and seeded z, every pair at `FLOOR`.
//!
//! **The directions.** As that test's: the uniform hvp takes h's
//! off-diagonal and its tangent as zero, so each direction is a
//! combination of four seeded ones (ḣ and each Ḃ_L symmetric and unit,
//! each ċ_r a unit doublet orthogonal to every root, ẇ unit and summing to
//! 0) whose three ḣ_rs, r < s, cancel; three such, from six seeded ones.
//! With ċ_r orthogonal to every root the generator's u is ċ.
//!
//! - **Symmetry**: ⟨a, H b⟩ = ⟨ḣ_a, ḣ̄_b⟩ + ⟨Ḃ_a, Λ̇_b⟩ + ⟨ċ_a, ẏ_b⟩ +
//!   ⟨ẇ_a, ṗ_b⟩ over the three directions, symmetric within `SYMMETRIC`
//!   of its largest element plus ε over the least kept metric eigenvalue
//!   over its largest (`docs/nevpt2_hessian.md`, "The bars": the asymmetry
//!   row's amplification, a rounding of ε in a metric turning a mode kept
//!   at σ_k by ε / σ_k, which the two triangles take from different
//!   products), `SYMMETRIC` the PC-QD product's own rounding
//!   (`nevpt2_pc_qd_product_symmetry_device.rs`'s).
//! - **The second difference**: ⟨a, H b⟩ against the five-point difference
//!   along b of G_a(t) = ⟨ḣ_a, h̄⟩ + ⟨Ḃ_a, Λ⟩ + ⟨ċ_a, ȳ⟩ + ⟨ẇ_a, p⟩, the
//!   gradient-level adjoint (`qd_adjoint_uniform_streamed` over
//!   `pc_effective_hamiltonian_uniform_adjoint` plus `zc::adjoint`; p_r =
//!   ∂/∂w_r, its weight bars plus ⟨𝒲, γ_r⟩) at (h + t ḣ_b, B + t Ḃ_b,
//!   c + t ċ_b, w + t ẇ_b), plus the root set's curvature the straight line
//!   misses, ½ Σ_r ⟨{K_a, K_b} c_r, ȳ_r⟩ = −½ Σ_rs (ċ_a,s·ċ_b,r +
//!   ċ_b,s·ċ_a,r)(c_s·ȳ_r) (the product is the Hessian in K,
//!   `hessian_product`'s "The QD product"), each within `DIFFERENCE` of
//!   the largest |⟨a, H b⟩| (`docs/nevpt2_hessian.md`, "The bars": every
//!   product against the five-point difference of its adjoint, 1e-7
//!   relative to the largest term). Φ^SA's share is a polynomial of
//!   degree three along the line, so the stencil is exact on it; E\[W\]'s
//!   is the stencil's truncation `h⁴ A⁽⁵⁾ / 30` and rounding `~ ε |G| / h`
//!   at `STEP`, the uniform E\[W\] test's step. The differences are
//!   committed (`nevpt2_qd_pc_uniform_hessian_product_device_fd.json`, the
//!   generator below; `docs/testing.md`, "Finite-difference references are
//!   generated, not recomputed"), written only where every class's dropped
//!   count is the point's at every stencil point; the curvature is taken
//!   at the point each run. The guard is G_a(0), each direction's, against
//!   the reference's copy, within `GUARD` of the largest past the kept
//!   modes' amplification, the symmetry's.
//! - **The lifts**: one a direction, every class's t* reported (printed),
//!   Sijrs's no lift, and nothing refused.
//!
//! The directions' own construction differences h's off-diagonal each
//! run, four evaluations of the model space's h a seeded direction on a
//! STO-3G cation: nothing is displaced but the functional's parameters,
//! and no check compares against it.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::class_solve;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::hessian_product::{
    product_len, qd_pc_uniform_hessian_product, qd_pc_uniform_hessian_product_pool,
    qd_pc_uniform_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::{HeldPool, uniform_adjoint_scratch};
use fb_mrpt::nevpt2::qd_adjoint::{
    QdAdjoint, active_hamiltonian, arrays_len, builders, pc_effective_hamiltonian_uniform_adjoint,
    qd_adjoint_uniform_streamed, streamed_lens, uniform_streamed_scratch,
};
use fb_mrpt::nevpt2::zc;

use crate::common::qd_point::{case_dir, ledger, must};
use crate::common::{fd, spin_square};

/// The open-shell cation SA-3.
const CASE: &str = "h2o_skew_cation_sto3g_sa3";
/// Its active electrons of each spin.
const SPINS: (usize, usize) = (3, 2);
/// The seed of h's and B's seeded parts and W, the point's
/// (`nevpt2_qd_uniform_tangent_device.rs`'s).
const SEED: u64 = 4883;
/// The seed of z and the directions.
const DIRECTIONS: u64 = 5368;
/// h's coupling off its diagonal blocks (`nevpt2_qd_uniform_adjoint_device.rs`'s).
const COUPLING: f64 = 5e-2;
/// PC's floor, of S's largest eigenvalue (`nevpt2_qd_uniform_adjoint_device.rs`'s).
const FLOOR: f64 = 1e-8;
/// Every walk at its whole extent.
const BATCH: Batch = Batch::Width(0);
/// The stencil's step, the uniform E\[W\] test's.
const STEP: f64 = 3.125e-5;
/// ⟨a, H b⟩ against the difference, of the largest |⟨a, H b⟩|.
const DIFFERENCE: f64 = 1e-7;
/// The pairing's asymmetry from rounding, of its largest element, past
/// the kept modes' amplification.
const SYMMETRIC: f64 = 1e-12;
const TEST: &str = "nevpt2_qd_pc_uniform_hessian_product_device";
/// What the reference was taken at: the step, the point's seed, and z's
/// seed and the first seeded direction's.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: SEED,
    directions: [DIRECTIONS, DIRECTIONS + 30],
};
/// The reference's one case.
const KEY: &str = "gradient";
/// The guard: G_a(0) against the stored one, of the largest, past the
/// kept modes' amplification (`nevpt2_pc_qd_hvp_device.rs`'s bar for the
/// functional at the point).
const GUARD: f64 = 1e-12;
/// The seeded directions combined into the three taken.
const SEEDED: usize = 6;

/// h̄, Λ, ȳ and p = ∂/∂w.
type Gradient = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// `n` seeded numbers of unit norm.
fn unit(seed: u64, n: usize) -> Vec<f64> {
    fd::direction(seed, n)
}

/// `x` symmetrized as an `m × m` matrix over its last `q` axis.
fn symmetric(x: &[f64], m: usize, q: usize) -> Vec<f64> {
    // Over a trailing q axis and out of place, which `symmetrize` is not.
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
    // atan2 rotations over 64 fixed sweeps, not `dense::jacobi`'s: the point's
    // frame, its vectors' signs and order, rests on these.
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
    let tables = fb_core_gpu::testing::ledger(&[0]).unwrap();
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

/// Root `r`'s block of `x`, `n_det` a root.
fn root(x: &[f64], r: usize, n_det: usize) -> &[f64] {
    &x[r * n_det..(r + 1) * n_det]
}

/// `Σ x y`.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// Slow: `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_qd_product_is_symmetric_and_the_difference_of_its_gradient() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    symmetric_and_the_difference_of_its_gradient(None);
}

/// The generator: the five-point difference of each G_a along each b, and
/// G_a at the point.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut cases = BTreeMap::new();
    symmetric_and_the_difference_of_its_gradient(Some(&mut cases));
    fd::write(TEST, &TAKEN, &cases);
}

/// The module's checks; with `write`, the differences taken and left in
/// it, without it, read from the committed reference and guarded.
#[expect(
    clippy::too_many_lines,
    reason = "the point, its directions, the product, the gradient along each and the checks, in order"
)]
fn symmetric_and_the_difference_of_its_gradient(write: Option<&mut BTreeMap<String, fd::Case>>) {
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
    let sigma_spans = SigmaSpans::new(&mut layout, &alpha, &beta).unwrap();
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
    let z = symmetric(&unit(DIRECTIONS, m2), m, 1);
    let zc_lens = zc::adjoint_scratch(&f, n, &sigma_spans);
    let count = 3;
    let (product_dev, product_pinned, product_work) =
        qd_pc_uniform_hessian_product_scratch(&f, &sigma_spans, n, count, (BATCH, lwork)).unwrap();
    let mut sigma = sigma_spans.carve(&lease, 0);

    // The model space's h whole and every root's dm1 at (h, B, c, w),
    // `active_hamiltonian`'s and the builders'.
    let model = |h: &[f64], b: &[f64], c: &[f64], weights: &[f64]| -> (Vec<f64>, Vec<Vec<f64>>) {
        let (dev, pinned) = f.builders_scratch(n_det).unwrap();
        let mut scratch = budget.device::<f64>(0, dev);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(a.pow(4))));
        let at: [DeviceBuf<f64>; 3] = [h, b, c].map(|x| upload(&budget, 0, stream, x).unwrap());
        let mut arrays = budget.device::<f64>(0, arrays_len(&f, n).0);
        let qd = builders(
            &gpu,
            &f,
            weights,
            (part(&at[0], 0, m2), part(&at[1], 0, bq)),
            sets,
            (&part(&at[2], 0, ny), Parity::None),
            &mut arrays,
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let pairs = qd.pairs();
        let gammas = (0..n)
            .map(|r| download(&budget, 0, stream, &pairs[r * (n + 1)].dm1).unwrap())
            .collect();
        (active_hamiltonian(&gpu, &pairs, &mut host).unwrap(), gammas)
    };

    // The roots turned within their span to diagonalize h.
    let golden = must(&dir, "ci").1;
    assert_eq!(golden.len(), ny, "one CASCI vector a root");
    let v = eigenvectors(&model(&h, &b, &golden, &weights).0, n);
    let c: Vec<f64> = (0..ny)
        .map(|k| {
            let (r, i) = (k / n_det, k % n_det);
            (0..n).map(|s| v[s * n + r] * golden[s * n_det + i]).sum()
        })
        .collect();
    let off = |x: &[f64]| -> Vec<f64> {
        (0..n)
            .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
            .map(|(r, s)| x[r * n + s])
            .collect()
    };
    println!(
        "h at the turned roots: off its diagonal at most {:.3e}",
        max_abs(&off(&model(&h, &b, &c, &weights).0))
    );

    // Seeded directions, and three combinations whose ḣ_rs, r < s, cancel.
    let seeded: Vec<[Vec<f64>; 4]> = (0..SEEDED as u64)
        .map(|k| {
            let raw = unit(DIRECTIONS + 30 + 4 * k, n);
            let mean = raw.iter().sum::<f64>() / n as f64;
            let w_dot: Vec<f64> = raw.iter().map(|x| x - mean).collect();
            let norm = w_dot.iter().map(|x| x * x).sum::<f64>().sqrt();
            [
                symmetric(&unit(DIRECTIONS + 31 + 4 * k, m2), m, 1),
                symmetric(&unit(DIRECTIONS + 32 + 4 * k, bq), m, q),
                ci_direction((&alpha, &beta), &c, n, DIRECTIONS + 100 + 10 * k),
                w_dot.iter().map(|x| x / norm).collect(),
            ]
        })
        .collect();
    let moved = |x: &[f64], d: &[f64], t: f64| -> Vec<f64> {
        x.iter().zip(d).map(|(x, y)| x + t * y).collect()
    };
    let off_rate = |[hd, bd, cd, wd]: &[Vec<f64>; 4]| -> Vec<f64> {
        let e = |t: f64| {
            off(&model(
                &moved(&h, hd, t),
                &moved(&b, bd, t),
                &moved(&c, cd, t),
                &moved(&weights, wd, t),
            )
            .0)
        };
        FIRST_5.accumulate(STEP, |k| e(f64::from(k) * STEP))
    };
    let h_dots: Vec<Vec<f64>> = seeded.iter().map(off_rate).collect();
    // The null vector of the 3 × 4 matrix of ḣ_rs over four seeded
    // directions, by cofactors.
    let det3 = |x: [[f64; 3]; 3]| -> f64 {
        x[0][0] * (x[1][1] * x[2][2] - x[1][2] * x[2][1])
            - x[0][1] * (x[1][0] * x[2][2] - x[1][2] * x[2][0])
            + x[0][2] * (x[1][0] * x[2][1] - x[1][1] * x[2][0])
    };
    let combined: Vec<[Vec<f64>; 4]> = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]]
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
            [0, 1, 2, 3].map(|part_of| {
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
    assert_eq!(combined.len(), count);
    let scale = h_dots.iter().fold(0.0_f64, |s, x| s.max(max_abs(x)));
    for (k, d) in combined.iter().enumerate() {
        println!(
            "direction {k}: ḣ off the diagonal {:.3e}, of the seeded ones' {scale:.3e}",
            max_abs(&off_rate(d))
        );
    }

    // The gradient-level adjoint of E[W] + Φ^SA at (h, B, c, w): its
    // elements, h̄, Λ, ȳ and p.
    let (walk_dev, walk_pinned) = uniform_adjoint_scratch(&counts, n, BATCH, lwork).unwrap();
    let gradient = |sigma: &mut Sigma<'_>,
                    h: &[f64],
                    b: &[f64],
                    c: &[f64],
                    weights: &[f64]|
     -> Result<(Vec<class_solve::ClassEnergies>, Gradient)> {
        let (dev, pinned) =
            uniform_streamed_scratch(&f, n, (n_det, Parity::None), (walk_dev, walk_pinned))?;
        let slot = fb_mrpt::integrals::streamed_scratch(&counts, f.tile_bytes);
        let (qa, qb) = streamed_lens(&f, n);
        let at_dev: [DeviceBuf<f64>; 3] = [h, b, c].map(|x| upload(&budget, 0, stream, x).unwrap());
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
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(zc_lens.1)));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let mut info = budget.device::<i32>(0, 1);
        let mut scratch = budget.device::<f64>(0, dev.max(zc_lens.0));
        let got: QdAdjoint<Vec<class_solve::ClassEnergies>> = qd_adjoint_uniform_streamed(
            &gpu,
            &f,
            weights,
            (part(&at_dev[0], 0, m2), &mut b_end),
            sets,
            (&part(&at_dev[2], 0, ny), Parity::None),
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
            (&mut part_mut(&mut stage, 0, 4 * slot), [end, bars_end]).into(),
            &mut scratch,
        )?;
        // Φ^SA's adjoint onto zeroed bars, then summed on the host.
        let z_dev = upload(&budget, 0, stream, &z).unwrap();
        let mut phi: [DeviceBuf<f64>; 4] =
            [m2, bq, ny, a * a].map(|l| upload(&budget, 0, stream, &vec![0.0; l]).unwrap());
        let mut work = vec![0.0; zc_lens.2];
        {
            let [ph, pl, py, pw] = &mut phi;
            zc::adjoint(
                &gpu,
                &f,
                (part(&at_dev[0], 0, m2), part(&at_dev[1], 0, bq)),
                (&mut *sigma, sets),
                (weights, part(&at_dev[2], 0, ny)),
                part(&z_dev, 0, m2),
                (ph, pl, py, pw),
                (&mut host, &mut work),
                &mut scratch,
            )?;
        }
        let phi: Vec<Vec<f64>> = [m2, bq, ny, a * a]
            .iter()
            .zip(&phi)
            .map(|(&l, x)| download(&budget, 0, stream, &part(x, 0, l)).unwrap())
            .collect();
        let sum =
            |x: Vec<f64>, y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(x, y)| x + y).collect() };
        let h_bar = sum(
            download(&budget, 0, stream, &part(&h_bar, 0, m2)).unwrap(),
            &phi[0],
        );
        let lambda = sum(lambda, &phi[1]);
        let y = sum(
            download(&budget, 0, stream, &part(&y, 0, ny)).unwrap(),
            &phi[2],
        );
        drop((scratch, host));
        let (_, gammas) = model(h, b, c, weights);
        let p = (0..n)
            .map(|r| got.weight_bars[r] + dot(&phi[3], &gammas[r]))
            .collect();
        Ok((got.walked, (h_bar, lambda, y, p)))
    };
    let dropped = |e: &[class_solve::ClassEnergies]| -> Vec<usize> {
        e.iter()
            .flat_map(|x| x.classes.iter().map(|k| k.dropped))
            .collect()
    };

    // The product along the three directions, in one chunk.
    let joined = |k: usize| -> Vec<f64> { combined.iter().flat_map(|d| d[k].clone()).collect() };
    let dirs: [DeviceBuf<f64>; 3] =
        [joined(0), joined(1), joined(2)].map(|x| upload(&budget, 0, stream, &x).unwrap());
    let w_dots = joined(3);
    let at_dev: [DeviceBuf<f64>; 4] =
        [&h[..], &b[..], &c[..], &z[..]].map(|x| upload(&budget, 0, stream, x).unwrap());
    let per = product_len(&f, ny);
    let mut product = budget.device::<f64>(0, count * per);
    let mut host = Some(budget.pinned::<f64>(0, product_pinned));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut info = budget.device::<i32>(0, 1);
    let mut work = vec![0.0; product_work];
    let mut scratch = budget.device::<f64>(0, product_dev);
    let slabs: Vec<usize> = qd_pc_uniform_hessian_product_pool(&counts, n).collect();
    let pool = HeldPool::new(slabs.iter().map(|&len| budget.heap::<f64>(len)).collect());
    let got = qd_pc_uniform_hessian_product(
        &gpu,
        &f,
        (part(&at_dev[0], 0, m2), part(&at_dev[1], 0, bq)),
        (&mut sigma, sets),
        (&weights, part(&at_dev[2], 0, ny)),
        (&w, part(&at_dev[3], 0, m2)),
        (BATCH, FLOOR, lwork),
        (
            part(&dirs[0], 0, count * m2),
            part(&dirs[1], 0, count * bq),
            part(&dirs[2], 0, count * ny),
            Some(&w_dots),
        ),
        &mut product,
        (&mut host, &mut host_info, &mut work, &pool),
        &mut scratch,
        &mut info,
    )
    .unwrap();
    drop((scratch, host));
    assert_eq!(pool.free(), slabs.len(), "every slab is back in the pool");
    assert_eq!(got.lifts.len(), count, "a lift set a direction");
    assert_eq!(got.p_dot.len(), count * n, "ṗ, n numbers a direction");
    let all = download(&budget, 0, stream, &part(&product, 0, count * per)).unwrap();
    let field = |k: usize, at: usize, len: usize| -> &[f64] {
        let start = at * count;
        &all[start + k * len..start + (k + 1) * len]
    };
    // The k × k pairing ⟨a, H b⟩ at [a][b].
    let pairing: Vec<Vec<f64>> = combined
        .iter()
        .map(|[hd, bd, cd, wd]| {
            (0..count)
                .map(|k| {
                    dot(hd, field(k, 0, m2))
                        + dot(bd, field(k, m2, bq))
                        + dot(cd, field(k, m2 + bq, ny))
                        + dot(wd, &got.p_dot[k * n..(k + 1) * n])
                })
                .collect()
        })
        .collect();
    let top = pairing
        .iter()
        .flatten()
        .fold(0.0_f64, |s, x| s.max(x.abs()));
    println!("⟨a, H b⟩: {pairing:?}");

    // The lifts, one a direction: reported, Sijrs's none.
    let sijrs = Class::ALL.iter().position(|&c| c == Class::Sijrs).unwrap();
    for (k, lifts) in got.lifts.iter().enumerate() {
        let steps: Vec<String> = Class::ALL
            .iter()
            .zip(lifts)
            .map(|(class, l)| format!("{class:?} {} null, t* {:.3e}", l.null, l.step))
            .collect();
        println!("direction {k}'s lifts: {}", steps.join("; "));
        assert!(
            lifts[sijrs].null == 0 && lifts[sijrs].step.is_infinite(),
            "Sijrs has no metric to lift"
        );
    }

    // Symmetry, past the kept modes' amplification.
    let kept = got
        .adjoint
        .walked
        .iter()
        .flat_map(|e| e.classes.iter())
        .filter(|c| c.kept > 0.0)
        .fold(f64::INFINITY, |s, c| s.min(c.kept));
    let bar = (SYMMETRIC + f64::EPSILON / kept) * top;
    for (x, row) in pairing.iter().enumerate() {
        for (y, column) in pairing.iter().enumerate().take(x) {
            let miss = (row[y] - column[x]).abs();
            println!(
                "⟨{x}, H {y}⟩ − ⟨{y}, H {x}⟩: {miss:.3e}, {:.3e} of the largest; the least kept \
                 {kept:.3e}",
                miss / top
            );
            assert!(
                miss <= bar,
                "the pairing's ({x}, {y}) asymmetry {miss:.3e} is over the bar {bar:.3e}"
            );
        }
    }

    // The second difference of the gradient's pairing along each b.
    let (point_elements, at_point) = gradient(&mut sigma, &h, &b, &c, &weights).unwrap();
    let point_dropped = dropped(&point_elements);
    let y0 = &at_point.2;
    let paired = |[ha, ba, ca, wa]: &[Vec<f64>; 4], s: &Gradient| -> f64 {
        dot(ha, &s.0) + dot(ba, &s.1) + dot(ca, &s.2) + dot(wa, &s.3)
    };
    let here: Vec<f64> = combined.iter().map(|a| paired(a, &at_point)).collect();
    // The five-point difference of G_a along b, at [b][a].
    let differences: Vec<Vec<f64>> = if let Some(cases) = write {
        let mut taken = Vec::new();
        for (j, [hb, bb, cb, wb]) in combined.iter().enumerate() {
            let mut along: Vec<Gradient> = Vec::new();
            for s in [-2.0, -1.0, 1.0, 2.0] {
                let t = s * STEP;
                let (e, g) = gradient(
                    &mut sigma,
                    &moved(&h, hb, t),
                    &moved(&b, bb, t),
                    &moved(&c, cb, t),
                    &moved(&weights, wb, t),
                )
                .unwrap();
                assert_eq!(
                    dropped(&e),
                    point_dropped,
                    "direction {j}: the point at {t:e} drops other modes than the point"
                );
                along.push(g);
            }
            // `along`'s points at -2, -1, 1 and 2 steps.
            let at = |k: i32| match k {
                -2 => 0,
                -1 => 1,
                1 => 2,
                _ => 3,
            };
            taken.push(
                combined
                    .iter()
                    .map(|a| FIRST_5.accumulate(STEP, |k| [paired(a, &along[at(k)])])[0])
                    .collect(),
            );
        }
        cases.insert(
            KEY.to_owned(),
            fd::Case {
                value: here,
                difference: taken.clone(),
            },
        );
        taken
    } else {
        let reference = fd::read(TEST, &TAKEN, KEY);
        let bar = (GUARD + f64::EPSILON / kept) * max_abs(&here);
        let moved_by = fd::guard(TEST, &reference, &here, bar);
        println!("G_a(0): {here:?}; the guard moved {moved_by:.2e} of the bar {bar:.2e}");
        reference.difference
    };
    for (j, [_, _, cb, _]) in combined.iter().enumerate() {
        for (i, [_, _, ca, _]) in combined.iter().enumerate() {
            // ½ Σ_r ⟨{K_a, K_b} c_r, ȳ_r⟩, with ċ ⊥ every root.
            let curvature: f64 = (0..n)
                .flat_map(|r| (0..n).map(move |s| (r, s)))
                .map(|(r, s)| {
                    let mix = dot(root(ca, s, n_det), root(cb, r, n_det))
                        + dot(root(cb, s, n_det), root(ca, r, n_det));
                    -0.5 * mix * dot(root(&c, s, n_det), root(y0, r, n_det))
                })
                .sum();
            let want = differences[j][i] + curvature;
            let miss = (pairing[i][j] - want).abs();
            println!(
                "⟨{i}, H {j}⟩ = {:.12e}: the difference {want:.12e} (curvature {curvature:.3e}), \
                 off by {miss:.3e} ({:.3e} of the largest)",
                pairing[i][j],
                miss / top
            );
            assert!(
                miss <= DIFFERENCE * top,
                "⟨{i}, H {j}⟩ misses the second difference by {miss:.3e}, over {DIFFERENCE:e} of \
                 the largest {top:.3e}"
            );
        }
    }
}
