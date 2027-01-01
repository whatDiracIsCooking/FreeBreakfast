//! `fb_mrpt::nevpt2::qd_adjoint::qd_adjoint_uniform_streamed` over
//! `pc_effective_hamiltonian_uniform_adjoint` on GPU 0 (tier 4), the
//! uniform PC-QD-NEVPT2's E[W] = Σ_MN W_MN C_MN run backwards
//! (`docs/nevpt2.md`, "The uniform perturber space"), at the
//! `qd_nevpt2/` goldens' states, each SA-3 at equal weights:
//! `h8_sto3g_sa3_polished`'s and `h2co_skew_ccpvdz_sa3`'s closed shells,
//! CAS(4,4) and CAS(4,3), and `h2o_skew_cation_sto3g_sa3`'s open-shell
//! cation, CAS(4,4), each root its committed CASCI vector at the committed
//! weights. The goldens commit MO blocks alone, no h over every orbital
//! nor B_cc and B_vv, so h and B are seeded around them: B the golden
//! blocks at their corners and seeded B_cc and B_vv of B_aa's size, h the
//! golden core and virtual orbital energies and active h1eff less the
//! Fock's two-electron part over that B at γ_SA on its diagonal blocks,
//! so the builders' ε and h1eff are near the goldens' and every class's
//! denominators of their size, and a seeded coupling of `COUPLING` off
//! them, both
//! symmetric. E[W] is defined at any (h, B, c); the states are the
//! goldens'.
//!
//! - **(a) ⟨h̄, ḣ⟩ + ⟨Λ, Ḃ⟩ + Σ_r ȳ_r·d_r against the five-point
//!   difference of E[W]** along one seeded direction a case but H₂CO
//!   (`DIFFERENCED`), at a seeded
//!   symmetric W of trace 1 and one of trace 0: ḣ and each Ḃ_L symmetric
//!   and unit, each root on the curve `(c_r + t d_r) / ‖c_r + t d_r‖`, d_r
//!   a seeded direction of the roots' spin (the singlet's projector, the
//!   doublet's) orthogonal to every root, whose tangent at 0 is d_r, so the
//!   PC metric's annihilated modes stay annihilated to second order and
//!   the floor `FLOOR` keeps every dropped count constant over the
//!   stencil, which the test asserts (`nevpt2_qd_functional_device.rs`'s
//!   reason). The forward is `uniform_f3s` and
//!   `pc_effective_hamiltonian_uniform` over `builders`' pairs at h
//!   whole, `active_hamiltonian`'s. **The bar**, 1e-7 of the largest term, is the
//!   state-specific E[W] test's at its step: the stencil's truncation, `h⁴
//!   E⁽⁵⁾ / 30`, E⁽⁵⁾ growing as the kept metric's smallest eigenvalue to
//!   the −5th, which the floor bounds, and its rounding, `~ ε |E| / h`;
//!   the run prints the miss against the difference at 2h beside it, the
//!   truncation's estimate.
//! - **The returned elements** are the forward's at the point within
//!   `SAME` hartree, and the weights' bars one a root and finite.
//! - **The model space's Hamiltonian**: `active_hamiltonian` over the
//!   goldens' own pair inputs is diagonal and differs root to root as the
//!   goldens' CASCI energies do, within `ENERGY` hartree (their CI's
//!   convergence): E_r less the shared core energy.
//! - **A rotation of the roots**, a seeded orthogonal R at fixed (h, B),
//!   moves no QD eigenvalue (H_eff = h + ½ (C + Cᵀ)) by more than
//!   `ROTATION` hartree: at equal weights γ_SA, so the builders, is
//!   unmoved, h turns as R h Rᵀ and the union's couplings with it, so
//!   H_eff turns and its eigenvalues are exact; the bar is the forward's
//!   rounding, ε |E| times the pencil's conditioning, well under it.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::class_solve;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::pc::uniform_scratch;
use fb_mrpt::nevpt2::pc_adjoint::uniform_adjoint_scratch;
use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mrpt::nevpt2::qd_adjoint::{
    QdAdjoint, active_hamiltonian, arrays_len, builders, pc_effective_hamiltonian_uniform_adjoint,
    qd_adjoint_uniform_streamed, streamed_lens, uniform_f3s, uniform_streamed_scratch,
};

use crate::common::qd_point::{OnCard, Point, RDMS, SHARED, case_dir, ledger, must, rotation};
use crate::common::{fd, singlet, spin_square};
use crate::nevpt2_qd_device::uniform_eigenvalues;

/// The goldens' cases, each SA-3 at equal weights: two closed shells
/// and the open shell.
const CASES: [&str; 3] = [
    "h8_sto3g_sa3_polished",
    "h2co_skew_ccpvdz_sa3",
    "h2o_skew_cation_sto3g_sa3",
];
/// The active electrons of each spin, a case's.
const SPINS: [(usize, usize); 3] = [(2, 2), (2, 2), (3, 2)];
/// Whether a case takes (a): H₂CO's seeded line moves a union mode across
/// `FLOOR` within the stencil, so its rotation alone is taken.
const DIFFERENCED: [bool; 3] = [true, false, true];
/// The seed of h's and B's seeded parts, W and the directions.
const SEED: u64 = 4876;
/// h's coupling off its diagonal blocks, before its unit matrix's scale.
const COUPLING: f64 = 5e-2;
/// PC's floor, of S's largest eigenvalue (`nevpt2_qd_functional_device.rs`'s).
const FLOOR: f64 = 1e-8;
/// Every walk at its whole extent.
const BATCH: Batch = Batch::Width(0);
/// The stencil's step, the state-specific E[W] test's.
const STEP: f64 = 3.125e-5;
/// ⟨bars, direction⟩ against the difference, of the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The adjoint's elements against the forward's, hartree.
const SAME: f64 = 1e-12;
/// The energies' differences against the goldens' CASCI ones, and h's
/// off-diagonal at their roots, hartree.
const ENERGY: f64 = 1e-10;
/// A QD eigenvalue's move under a rotation of the roots, hartree.
const ROTATION: f64 = 1e-10;

/// The adjoint's result, h̄, Λ and ȳ.
type Adjoint = (
    QdAdjoint<Vec<class_solve::ClassEnergies>>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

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
/// where the golden commits nothing.
fn point(name: &str, c: &Counts) -> (Vec<f64>, Vec<f64>) {
    let dir = case_dir(name);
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
        let r = fd::direction(seed, nx * nx * q);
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
    // The Fock's two-electron part over B at γ_SA: h's diagonal blocks
    // are the golden orbital energies and h1eff less it.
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

/// Each root's direction: a seeded one of the roots' spin, orthogonal to
/// every root, unit.
fn directions(sets: (&StringSet, &StringSet), roots: &[f64], n: usize) -> Vec<f64> {
    let dim = roots.len() / n;
    let (alpha, beta) = sets;
    (0..n)
        .flat_map(|r| {
            let raw = unit(SEED + 10 + r as u64, dim);
            let mut d = if alpha.n_electrons() == beta.n_electrons() {
                singlet(alpha, beta, &raw)
            } else {
                // S² at S_z = 1/2 is `spin_square`'s plus 3/4, and the
                // doublet's projector against the quartet (15 − 4 S²) / 12.
                let s = spin_square(alpha, beta, &raw);
                raw.iter()
                    .zip(&s)
                    .map(|(x, s)| (15.0 * x - 4.0 * (s + 0.75 * x)) / 12.0)
                    .collect()
            };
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

/// The roots on their curves at `t`.
fn on_curve(roots: &[f64], d: &[f64], n: usize, t: f64) -> Vec<f64> {
    let dim = roots.len() / n;
    roots
        .chunks(dim)
        .zip(d.chunks(dim))
        .flat_map(|(c, d)| {
            let v: Vec<f64> = c.iter().zip(d).map(|(x, y)| x + t * y).collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(move |x| x / norm)
        })
        .collect()
}

/// A seeded symmetric W of trace `trace`.
fn model_w(n: usize, seed: u64, trace: f64) -> Vec<f64> {
    let w = symmetric(&unit(seed, n * n), n, 1);
    let shift = (trace - (0..n).map(|k| w[k * (n + 1)]).sum::<f64>()) / n as f64;
    (0..n * n)
        .map(|k| w[k] + if k % (n + 1) == 0 { shift } else { 0.0 })
        .collect()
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The module's checks at [`CASES`]' `at`.
#[expect(
    clippy::too_many_lines,
    reason = "each case's point, its adjoint, its forward and the stencil, in order"
)]
fn e_w_bars(at: std::ops::Range<usize>) {
    fb_ci::check_library().unwrap();
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    for ((case, &(n_alpha, n_beta)), differenced) in (CASES.iter().zip(&SPINS).zip(DIFFERENCED))
        .skip(at.start)
        .take(at.len())
    {
        let dir = case_dir(case);
        let (aa, _) = must(&dir, "B_aa");
        let (cv, _) = must(&dir, "B_cv");
        let counts = Counts {
            aux: aa[0],
            core: cv[1],
            act: aa[1],
            virt: cv[2],
        };
        let energies = must(&dir, "casci_energies").1;
        let weights = must(&dir, "weights").1;
        let n = energies.len();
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
        let (m, q) = (f.n_mo(), counts.aux);
        let (m2, bq, vl) = (m * m, m * m * q, n * n_det);
        let lwork = lwork(&gpu, &counts, n);

        // The model space's energies over the goldens' own inputs.
        {
            let mut fields: Vec<Vec<f64>> = SHARED.iter().map(|k| must(&dir, k).1).collect();
            for p in 0..n * n {
                let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
                fields.extend(RDMS.iter().map(|k| must(&pair, k).1));
            }
            let golden = Point {
                n,
                fields,
                b: vec![0.0; bq],
            };
            let card = OnCard::new(&budget, stream, &counts, &golden);
            let mut host = Some(budget.pinned::<f64>(0, counts.act.pow(4)));
            let got = active_hamiltonian(&gpu, &card.pairs(&golden), &mut host).unwrap();
            for r in 1..n {
                let miss = ((got[r * (n + 1)] - got[0]) - (energies[r] - energies[0])).abs();
                assert!(
                    miss <= ENERGY,
                    "{case}: root {r}'s active energy above root 0's misses the CASCI \
                     energies' by {miss:.3e}, over {ENERGY:e}"
                );
            }
            let off = (0..n * n)
                .filter(|at| at % (n + 1) != 0)
                .fold(0.0_f64, |m, at| m.max(got[at].abs()));
            println!("{case}: the goldens' h off its diagonal at most {off:.3e}");
            assert!(
                off <= ENERGY,
                "{case}: the goldens' roots couple through H by {off:.3e}, over {ENERGY:e}"
            );
        }

        let (h, b) = point(case, &counts);
        let c = must(&dir, "ci").1;
        assert_eq!(c.len(), vl, "{case}: one CASCI vector a root");
        let h_dot = symmetric(&unit(SEED + 4, m2), m, 1);
        let b_dot = symmetric(&unit(SEED + 5, bq), m, q);
        let c_dot = directions((&alpha, &beta), &c, n);
        let ws = [model_w(n, SEED + 6, 1.0), model_w(n, SEED + 7, 0.0)];

        // The adjoint at W: its result, h̄, Λ and ȳ.
        let (walk_dev, walk_pinned) = uniform_adjoint_scratch(&counts, n, BATCH, lwork).unwrap();
        let (dev, pinned) =
            uniform_streamed_scratch(&f, n, (n_det, Parity::None), (walk_dev, walk_pinned))
                .unwrap();
        let slot = fb_mrpt::integrals::streamed_scratch(&counts, f.tile_bytes);
        let (qa, qb) = streamed_lens(&f, n);
        let adjoint = |w: &[f64]| -> Result<Adjoint> {
            let at_dev: [DeviceBuf<f64>; 2] =
                [&h[..], &c[..]].map(|x| upload(&budget, 0, stream, x).unwrap());
            let mut b_end = Some(budget.pinned::<f64>(0, bq));
            b_end.as_mut().unwrap()[..bq].copy_from_slice(&b);
            let mut arrays = budget.device::<f64>(0, qa);
            let mut bars = budget.device::<f64>(0, qb);
            let mut h_bar = budget.device::<f64>(0, m2);
            let mut y = budget.device::<f64>(0, vl);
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
            let got = qd_adjoint_uniform_streamed(
                &gpu,
                &f,
                &weights,
                (part(&at_dev[0], 0, m2), &mut b_end),
                sets,
                (&part(&at_dev[1], 0, vl), Parity::None),
                |_, pairs, source, bars, target, host, scratch| {
                    pc_effective_hamiltonian_uniform_adjoint(
                        &gpu,
                        &counts,
                        source,
                        pairs,
                        w,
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
            let h_bar = download(&budget, 0, stream, &part(&h_bar, 0, m2)).unwrap();
            let y = download(&budget, 0, stream, &part(&y, 0, vl)).unwrap();
            Ok((got, h_bar, lambda, y))
        };

        // The forward: E[W] at each W and every class's dropped count.
        let (fd_dev, fd_pinned) = {
            let (a, p) = f.builders_scratch(n_det).unwrap();
            let (sa, sp) = uniform_scratch(&counts, n, BATCH, lwork).unwrap();
            (
                a.max(sa).max(4 * counts.act.pow(6)),
                p.max(sp).max(counts.act.pow(4)),
            )
        };
        let mut scratch = budget.device::<f64>(0, fd_dev);
        let mut host = Some(budget.pinned::<f64>(0, fd_pinned));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let mut info = budget.device::<i32>(0, 1);
        let mut forward =
            |h: &[f64], b: &[f64], c: &[f64]| -> (Vec<class_solve::ClassEnergies>, Vec<f64>) {
                let at: [DeviceBuf<f64>; 3] =
                    [h, b, c].map(|x| upload(&budget, 0, stream, x).unwrap());
                let mut arrays = budget.device::<f64>(0, arrays_len(&f, n).0);
                let mut f3s = budget.device::<f64>(0, 2 * n * (n - 1) * counts.act.pow(6));
                let qd = builders(
                    &gpu,
                    &f,
                    &weights,
                    (part(&at[0], 0, m2), part(&at[1], 0, bq)),
                    sets,
                    (&part(&at[2], 0, vl), Parity::None),
                    &mut arrays,
                    &mut host,
                    &mut scratch,
                )
                .unwrap();
                uniform_f3s(
                    &gpu,
                    &f,
                    &qd,
                    sets,
                    (&part(&at[2], 0, vl), Parity::None),
                    &mut f3s,
                    &mut scratch,
                )
                .unwrap();
                let pairs = qd.uniform_pairs(&f3s);
                let model = active_hamiltonian(&gpu, &pairs, &mut host).unwrap();
                let given: Vec<_> = pairs.into_iter().map(Some).collect();
                let got = pc_effective_hamiltonian_uniform(
                    &gpu,
                    &counts,
                    &qd.blocks(),
                    &given,
                    (&model, false),
                    BATCH,
                    FLOOR,
                    &mut host,
                    &mut host_info,
                    &mut scratch,
                    &mut info,
                )
                .unwrap();
                (got, model)
            };
        let e_w = |e: &[class_solve::ClassEnergies], w: &[f64]| -> f64 {
            e.iter().zip(w).map(|(x, w)| w * x.total).sum()
        };
        let dropped = |e: &[class_solve::ClassEnergies]| -> Vec<usize> {
            e.iter()
                .flat_map(|x| x.classes.iter().map(|k| k.dropped))
                .collect()
        };
        let (at, model) = forward(&h, &b, &c);

        // The roots turned by a seeded orthogonal R, |r′⟩ = Σ_s R_rs |s⟩,
        // at fixed (h, B): the QD eigenvalues unmoved.
        {
            let turn = rotation(SEED + 8, n);
            let dim = n_det;
            let turned: Vec<f64> = (0..n * dim)
                .map(|k| {
                    (0..n)
                        .map(|s| turn[(k / dim) * n + s] * c[s * dim + k % dim])
                        .sum()
                })
                .collect();
            let (got, model_turned) = forward(&h, &b, &turned);
            let (before, after) = (
                uniform_eigenvalues(&model, &at, n),
                uniform_eigenvalues(&model_turned, &got, n),
            );
            let worst = before
                .iter()
                .zip(&after)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            println!(
                "{case}: the QD eigenvalues {before:?} move by at most {worst:.3e} under a \
                 rotation of the roots"
            );
            assert!(
                worst <= ROTATION,
                "{case}: a rotation of the roots moves a QD eigenvalue by {worst:.3e}, over \
                 {ROTATION:e}"
            );
            assert_eq!(
                dropped(&got).iter().sum::<usize>(),
                dropped(&at).iter().sum::<usize>(),
                "{case}: the rotation keeps the union's dropped counts"
            );
        }
        if !differenced {
            continue;
        }

        let mut along = |t: f64| {
            let moved = |x: &[f64], d: &[f64]| -> Vec<f64> {
                x.iter().zip(d).map(|(x, y)| x + t * y).collect()
            };
            forward(
                &moved(&h, &h_dot),
                &moved(&b, &b_dot),
                &on_curve(&c, &c_dot, n, t),
            )
            .0
        };
        let stencil: Vec<Vec<class_solve::ClassEnergies>> =
            [-2.0, -1.0, 1.0, 2.0, -4.0, -2.0, 2.0, 4.0]
                .iter()
                .map(|&k| along(k * STEP))
                .collect();
        for (k, s) in stencil.iter().enumerate() {
            assert_eq!(
                dropped(s),
                dropped(&at),
                "{case}: stencil point {k} drops other modes than the point"
            );
        }
        drop(forward);
        drop((scratch, host));

        for (which, w) in ["trace 1", "trace 0"].iter().zip(&ws) {
            let (got, h_bar, lambda, y) = adjoint(w).unwrap();
            for (k, (mine, theirs)) in got.walked.iter().zip(&at).enumerate() {
                let miss = (mine.total - theirs.total).abs();
                assert!(
                    miss <= SAME,
                    "{case} at W of {which}: element {k} is {miss:.3e} off the forward's"
                );
            }
            assert!(
                got.weight_bars.len() == n && got.weight_bars.iter().all(|x| x.is_finite()),
                "{case}: one finite weight bar a root"
            );
            let terms = [dot(&h_bar, &h_dot), dot(&lambda, &b_dot), dot(&y, &c_dot)];
            let analytic: f64 = terms.iter().sum();
            let e = |k: usize| e_w(&stencil[k], w);
            let five = |o: usize, step: f64| {
                let mut at = (o..o + 4).map(&e);
                FIRST_5.accumulate(step, |_| [at.next().expect("a value at each offset")])[0]
            };
            let diff = five(0, STEP);
            let coarse = five(4, 2.0 * STEP);
            let largest = terms.iter().fold(0.0_f64, |l, t| l.max(t.abs()));
            let miss = (analytic - diff).abs();
            println!(
                "{case} at W of {which}: terms (h, B, c) {terms:?}, the difference {diff:.9e}, \
                 the miss {miss:.3e}, at 2h {:.3e}",
                (analytic - coarse).abs()
            );
            assert!(
                miss <= DIFFERENCE * largest,
                "{case} at W of {which}: ⟨bars, v⟩ = {analytic:.9e} misses the five-point \
                 difference {diff:.9e} by {miss:.3e}, over {DIFFERENCE:e} of the largest term \
                 {largest:.3e}"
            );
        }
    }
}

/// The gate's: H₈, one of the differenced cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_h8_uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots() {
    e_w_bars(0..1);
}

/// Slow (`docs/testing.md`, "Slow cases"): three cases' five-point
/// differences;
/// `at_h8_uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots`
/// is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots() {
    if fb_core::testing::fast_tests() {
        return;
    }
    e_w_bars(0..CASES.len());
}
