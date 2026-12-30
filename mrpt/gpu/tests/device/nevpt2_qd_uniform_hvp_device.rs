//! `fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp` on GPU
//! 0 (tier 4), the uniform PC-QD-NEVPT2's product along a direction of
//! every pair's inputs, on `qd_nevpt2/`'s `h8_sto3g_sa3_polished` (three
//! roots, CAS(4,4)) and `h2o_skew_cation_sto3g_sa3` (the open-shell cation
//! SA-3), the shared point of `common::qd_point` (B and the `h1e_v` moved
//! off their symmetric point), at a seeded symmetric W. The base walks
//! are `pc_adjoint::uniform_class_walk`'s at the point, h = diag of
//! `qd_adjoint::active_hamiltonian`'s and W, their report on, and h̄ the
//! sum of what they laid.
//!
//! - **(c) Symmetric**: ⟨a, H b⟩ = ⟨b, H a⟩ over two seeded directions,
//!   within 1e-10 of the largest of either side's terms (`pc_hvp`'s
//!   "Exact by degree, not a difference": only rounding separates them).
//! - **(c) ⟨a, H a⟩ against the second difference of E\[W\]** along a, E
//!   `pc_effective_hamiltonian_uniform`'s total at h whole (h =
//!   `active_hamiltonian`'s at each point of the line), the five-point
//!   stencil at `STEP`, committed (`nevpt2_qd_uniform_hvp_device_fd.json`,
//!   the generator below; `docs/testing.md`, "Finite-difference references
//!   are generated, not recomputed"), within 1e-6 of ⟨a, H a⟩'s largest
//!   term: the stencil's truncation `h⁴ f⁽⁶⁾ / 90` and its rounding
//!   `~ 16 ε |f| / (3 h²)` are both under it there (`STEP`'s note); the
//!   generator writes nothing unless each class's dropped count is
//!   constant over the stencil. The guard is E\[W\] at the undisplaced
//!   point against the reference's copy.
//!
//! Both at `[hessian] pc_floor`'s default, 1e-10, with every pair's dm1,
//! dm2 and dm3 held (a random RDM direction lifts the cut's null modes
//! within a step), and at the closed-shell point at a raised floor, 2e-3,
//! with each pair's RDMs moved along themselves, so the stack moves and
//! h̄'s pass through the direction's RDMs is read.
//!
//! The gate runs the second difference along a alone, at
//! `h8_sto3g_sa3_polished` and the default floor
//! (`along_one_direction_the_uniform_product_is_the_second_difference`);
//! the symmetry, the cation and the moved RDMs are the nightly's
//! (`docs/testing.md`, "Slow cases").
//!
//! **A direction's ḣ is diagonal.** The product takes h's off-diagonal
//! as zero (it takes no turning frame's tangent), so each direction's integrals
//! are projected, on the host, off the three gradients of ḣ_rs, r < s,
//! less the RDMs' share: along it h's off-diagonal moves at second order
//! alone, which h̄'s pass through the direction's fields and RDMs carries.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc::{ClassEnergies, uniform_scratch};
use fb_mrpt::nevpt2::pc_adjoint::{Held, HeldPool, uniform_adjoint_scratch, uniform_class_walk};
use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mrpt::nevpt2::qd_adjoint::active_hamiltonian;
use fb_mrpt::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_uniform_hvp, pc_effective_hamiltonian_uniform_hvp_pool,
    pc_effective_hamiltonian_uniform_hvp_scratch,
};
use fb_mrpt::nevpt2::sc::EnergyInputs;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, ledger, load, terms,
};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The open-shell cation SA-3.
const CATION: &str = "h2o_skew_cation_sto3g_sa3";
/// The directions' and W's seeds.
const SEED: u64 = 4879;
/// `[hessian] pc_floor`'s default.
const FLOOR: f64 = 1e-10;
/// A floor that drops real modes of the stack
/// (`nevpt2_uniform_hvp_device.rs`'s).
const RAISED: f64 = 2e-3;
/// ⟨a, H b⟩ against ⟨b, H a⟩, of the largest term on either side.
const SYMMETRY: f64 = 1e-10;
/// The second difference's step: at 5e-5 the stencil's truncation
/// misses by 2.5e-6 of the largest term at `h8_sto3g_sa3_polished` (4e-5
/// at 1e-4, the h⁴ ratio), so a half of it takes a sixteenth of that,
/// while the rounding `~ 16 ε |f| / (3 h²)` stays near 1e-8 of it.
const STEP: f64 = 2.5e-5;
/// The step at the raised floor, whose terms are smaller
/// (`nevpt2_uniform_hvp_device.rs`'s `RAISED_STEP`).
const RAISED_STEP: f64 = 2e-4;
/// ⟨a, H a⟩ against the second difference, of its largest term.
const DIFFERENCE: f64 = 1e-6;
const TEST: &str = "nevpt2_qd_uniform_hvp_device";
/// What the reference was taken at: [`STEP`] ([`RAISED_STEP`] at the
/// raised floor), W's seed, and the two directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: SEED + 2,
    directions: [SEED, SEED + 1],
};
/// The guard: E\[W\] at the undisplaced point
/// (`nevpt2_pc_qd_hvp_device.rs`'s bar for the functional at the point).
const GUARD: f64 = 1e-12;

/// A reference's case: its key, the golden, the floor and the RDMs' share,
/// and the stencil's step.
type Case = (&'static str, &'static str, (f64, f64), f64);
/// The default floor at the closed-shell point, at the cation, and the
/// raised floor with the RDMs moved.
const CASES: [Case; 3] = [
    ("default", CASE, (FLOOR, 0.0), STEP),
    ("cation", CATION, (FLOOR, 0.0), STEP),
    ("raised", CASE, (RAISED, 1.0), RAISED_STEP),
];

/// E\[W\]: Σ_I w_I E_I over the roots' totals `got`.
fn e_w(got: &[ClassEnergies], w: &[f64]) -> f64 {
    got.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// W, seeded and symmetric.
fn model_w(n: usize) -> Vec<f64> {
    let r = fd::direction(SEED + 2, n * n);
    (0..n * n)
        .map(|at| 0.5 * (r[at] + r[(at % n) * n + at / n]))
        .collect()
}

/// a_rs of `p`'s pair `(r, s)` on the host (`active_hamiltonian`'s
/// unsymmetrized element) and its gradient in (h1e, h2e) at `p`'s RDMs.
fn element(p: &Point, a: usize, pair: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let (h1e, h2e) = (&p.fields[0], &p.fields[1]);
    let (dm1, dm2) = (
        &p.fields[p.rdm(pair / p.n, pair % p.n, 0)],
        &p.fields[p.rdm(pair / p.n, pair % p.n, 1)],
    );
    let at4 = |t: usize, u: usize, v: usize, w: usize| ((t * a + u) * a + v) * a + w;
    let g1 = dm1.clone();
    let mut g2 = vec![0.0; a.pow(4)];
    let mut value = 0.0;
    for ps in 0..a * a {
        let (pp, s) = (ps / a, ps % a);
        let k: f64 = (0..a).map(|x| h2e[at4(pp, x, x, s)]).sum();
        value += (h1e[ps] - 0.5 * k) * dm1[ps];
        for x in 0..a {
            g2[at4(pp, x, x, s)] -= 0.5 * dm1[ps];
        }
    }
    for (k, &d) in dm2.iter().enumerate() {
        let (t, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
        value += 0.5 * h2e[at4(t, v, u, w)] * d;
        g2[at4(t, v, u, w)] += 0.5 * d;
    }
    (value, g1, g2)
}

/// The direction of `seed`: every field and B a unit vector of its own
/// but every pair's dm1, dm2 and dm3, each along itself by its share of a
/// seeded unit vector times `rdms` (0 holds them), then h1e and h2e
/// moved so that ḣ_rs = 0 for r ≠ s to first order.
fn direction(seed: u64, at: &Point, a: usize, rdms: f64) -> Point {
    let n = at.n;
    let mut d = Point {
        n,
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(seed * 1000 + k as u64, f.len()))
            .collect(),
        b: fd::direction(seed * 1000 + 999, at.b.len()),
    };
    let along = fd::direction(seed * 1000 + 997, 3 * n * n);
    for pair in 0..n * n {
        for k in 0..3 {
            let f = at.rdm(pair / n, pair % n, k);
            let share = rdms * along[3 * pair + k];
            d.fields[f] = at.fields[f].iter().map(|x| share * x).collect();
        }
    }
    // ḣ_rs = g_rs · (ḣ1e, ḣ2e) + c_rs, c_rs the RDMs' share (a_rs at the
    // point's integrals along the RDMs' direction, bilinear): h1e and
    // h2e projected so each r < s vanishes.
    let mut along_rdms = at.clone();
    for pair in 0..n * n {
        for k in 0..2 {
            let f = at.rdm(pair / n, pair % n, k);
            along_rdms.fields[f].clone_from(&d.fields[f]);
        }
    }
    let joined = |g1: &[f64], g2: &[f64]| -> Vec<f64> { g1.iter().chain(g2).copied().collect() };
    let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();
    for r in 0..n {
        for s in r + 1..n {
            let (_, g1, g2) = element(at, a, r * n + s);
            let (_, h1, h2) = element(at, a, s * n + r);
            let g: Vec<f64> = joined(&g1, &g2)
                .iter()
                .zip(joined(&h1, &h2))
                .map(|(x, y)| 0.5 * (x + y))
                .collect();
            let c =
                0.5 * (element(&along_rdms, a, r * n + s).0 + element(&along_rdms, a, s * n + r).0);
            rows.push((g, c));
        }
    }
    let mut x = joined(&d.fields[0], &d.fields[1]);
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(p, q)| p * q).sum::<f64>();
    // Solve G Gᵀ y = G x + c, then x ← x − Gᵀ y: n (n − 1) / 2 rows.
    let k = rows.len();
    let mut gram: Vec<f64> = (0..k * k)
        .map(|ij| dot(&rows[ij / k].0, &rows[ij % k].0))
        .collect();
    let mut rhs: Vec<f64> = rows.iter().map(|(g, c)| dot(g, &x) + c).collect();
    for col in 0..k {
        let pivot = gram[col * k + col];
        for row in col + 1..k {
            let f = gram[row * k + col] / pivot;
            for j in col..k {
                gram[row * k + j] -= f * gram[col * k + j];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut y = vec![0.0; k];
    for row in (0..k).rev() {
        let tail: f64 = (row + 1..k).map(|j| gram[row * k + j] * y[j]).sum();
        y[row] = (rhs[row] - tail) / gram[row * k + row];
    }
    for (yi, (g, _)) in y.iter().zip(&rows) {
        for (xi, gi) in x.iter_mut().zip(g) {
            *xi -= yi * gi;
        }
    }
    let a2 = a * a;
    d.fields[0] = x[..a2].to_vec();
    d.fields[1] = x[a2..].to_vec();
    d
}

/// syevd's work at every order up to `roots` times the largest basis.
fn lwork(gpu: &GpuResources, c: &Counts, roots: usize) -> usize {
    let top = roots * c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap()
}

/// h whole at `p`, `active_hamiltonian`'s.
fn model_h(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point) -> Vec<f64> {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let mut host = Some(budget.pinned::<f64>(0, c.act.pow(4)));
    active_hamiltonian(gpu, &card.pairs(p), &mut host).unwrap()
}

/// The forward's n² elements at `p` at h whole.
fn forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, floor): (&Counts, f64),
    p: &Point,
) -> Vec<ClassEnergies> {
    let h = model_h(budget, gpu, c, p);
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = uniform_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs: Vec<Option<EnergyInputs<'_>>> = card.pairs(p).into_iter().map(Some).collect();
    pc_effective_hamiltonian_uniform(
        gpu,
        c,
        &card.blocks,
        &pairs,
        (&h, false),
        Batch::Width(0),
        floor,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap()
}

/// Zeroed bars of `sets` directions' pairs of `p` handed to `run` with
/// their Λs and h̄, and brought back laid as `Point`'s fields (the shared
/// ones summed over the pairs), with h̄.
fn with_bars<R>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    sets: usize,
    run: impl FnOnce(&mut [EnergyBars<'_>], &mut [PartMut<'_, f64>], &mut [f64]) -> R,
) -> (R, Vec<Bars>, Vec<f64>) {
    let stream = gpu.stream();
    let nn = p.n * p.n;
    let mut bufs: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> = (0..sets * nn)
        .map(|_| bar_buffers(budget, stream, p))
        .collect();
    let mut energies: Vec<(Vec<f64>, Vec<f64>)> = (0..sets * nn)
        .map(|_| (vec![0.0; c.core], vec![0.0; c.virt]))
        .collect();
    let mut lambdas: Vec<DeviceBuf<f64>> = (0..sets)
        .map(|_| upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap())
        .collect();
    let mut h_bar = vec![0.0; nn];
    let got = {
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
        let len = p.b.len();
        let mut parts: Vec<PartMut<'_, f64>> =
            lambdas.iter_mut().map(|l| part_mut(l, 0, len)).collect();
        run(&mut bars, &mut parts, &mut h_bar)
    };
    let out = (0..sets)
        .map(|u| {
            let mut fields: Vec<Vec<f64>> = (0..SHARED.len())
                .map(|f| vec![0.0; p.fields[f].len()])
                .collect();
            let mut rdms = Vec::new();
            for at in u * nn..(u + 1) * nn {
                let ((bufs, lens), (e_core, e_virt)) = (&bufs[at], &energies[at]);
                for (f, (b, &l)) in bufs.iter().zip(lens).enumerate() {
                    let got = download(budget, 0, stream, &part(b, 0, l)).unwrap();
                    if f < 5 {
                        for (to, x) in fields[f].iter_mut().zip(&got) {
                            *to += x;
                        }
                    } else {
                        rdms.push(got);
                    }
                }
                for (to, x) in fields[5].iter_mut().zip(e_core) {
                    *to += x;
                }
                for (to, x) in fields[6].iter_mut().zip(e_virt) {
                    *to += x;
                }
            }
            fields.extend(rdms);
            assert_eq!(fields.len(), SHARED.len() + nn * RDMS.len());
            let lambda = download(budget, 0, stream, &part(&lambdas[u], 0, p.b.len())).unwrap();
            Bars { fields, lambda }
        })
        .collect();
    (got, out, h_bar)
}

/// The eight base walks at `p`, h = diag(h whole) and `w`, their report
/// on, and the h̄ they laid.
fn base_walks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, floor): (&Counts, f64),
    p: &Point,
    (h, w): (&[f64], &[f64]),
) -> (Vec<Held>, Vec<f64>) {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) =
        uniform_adjoint_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs = card.pairs(p);
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let (held, _, h_bar) = with_bars(budget, gpu, c, p, 1, |bars, lambdas, h_bar| {
        Class::ALL
            .iter()
            .map(|&class| {
                if class == Class::Sijrs {
                    return Held::default();
                }
                uniform_class_walk(
                    gpu,
                    class,
                    c,
                    &card.blocks,
                    &refs,
                    (h, w),
                    (Batch::Width(0), floor),
                    (None, true),
                    bars,
                    h_bar,
                    (&mut lambdas[0], 0),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap()
                .1
            })
            .collect::<Vec<Held>>()
    });
    (held, h_bar)
}

/// The product along `dirs` at `p`: each direction's bars.
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, floor): (&Counts, f64),
    p: &Point,
    w: &[f64],
    (bases, h_bar): (&[Held], &[f64]),
    dirs: &[&Point],
) -> Vec<Bars> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dots: Vec<OnCard> = dirs
        .iter()
        .map(|d| OnCard::new(budget, stream, c, d))
        .collect();
    let (dev, pinned) =
        pc_effective_hamiltonian_uniform_hvp_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n))
            .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    // Exactly the declared slabs: a lend past the declaration fails.
    let slabs: Vec<usize> = pc_effective_hamiltonian_uniform_hvp_pool(c, p.n).collect();
    let pool = HeldPool::new(slabs.iter().map(|&len| budget.heap::<f64>(len)).collect());
    let pairs = card.pairs(p);
    let entries: Vec<Vec<EnergyInputs<'_>>> =
        dots.iter().zip(dirs).map(|(o, d)| o.pairs(d)).collect();
    let directions: Vec<_> = dots
        .iter()
        .zip(&entries)
        .map(|(o, e)| (&o.blocks, &e[..]))
        .collect();
    let ((), bars, _) = with_bars(budget, gpu, c, p, dirs.len(), |bars, lambdas, _| {
        pc_effective_hamiltonian_uniform_hvp(
            gpu,
            c,
            &card.blocks,
            &pairs,
            w,
            (Batch::Width(0), floor),
            (bases, h_bar, &pool),
            &directions,
            bars,
            (lambdas, 0),
            (&mut host, &mut host_info),
            (&mut work, &mut info),
        )
        .unwrap();
    });
    assert_eq!(pool.free(), slabs.len(), "every slab is back in the pool");
    bars
}

/// The module's two (c) checks at the case `(key, case, (floor, rdms),
/// step)`; with `symmetric` false, the second difference alone, along a
/// alone.
fn symmetric_and_the_second_difference(&(key, case, (floor, rdms), step): &Case, symmetric: bool) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(case);
    let n = at.n;
    let w = model_w(n);
    let whole = model_h(&budget, &gpu, &c, &at);
    let h: Vec<f64> = (0..n * n)
        .map(|k| if k % (n + 1) == 0 { whole[k] } else { 0.0 })
        .collect();
    let off = (0..n * n)
        .filter(|k| k % (n + 1) != 0)
        .fold(0.0_f64, |m, k| m.max(whole[k].abs()));
    let (a, b) = (
        direction(SEED, &at, c.act, rdms),
        direction(SEED + 1, &at, c.act, rdms),
    );
    let (bases, h_bar) = base_walks(&budget, &gpu, (&c, floor), &at, (&h, &w));
    let dirs: &[&Point] = if symmetric { &[&a, &b] } else { &[&a] };
    let got = product(&budget, &gpu, (&c, floor), &at, &w, (&bases, &h_bar), dirs);
    let aa = terms(&got[0], &a);
    let sum = |t: &[f64]| t.iter().sum::<f64>();
    let reference = fd::read(TEST, &TAKEN, key);
    let base = forward(&budget, &gpu, (&c, floor), &at);
    fd::guard(TEST, &reference, &[e_w(&base, &w)], GUARD);
    let diff = reference.difference[0][0];
    let miss = (sum(&aa) - diff).abs();
    eprintln!(
        "{case} at the floor {floor:e}, RDMs' share {rdms}: h's largest off-diagonal {off:.1e}; \
         ⟨a, H a⟩ {:.12e}, second difference {diff:.12e}, off {:.1e} of the largest term {:.1e} \
         at the step {step:e}",
        sum(&aa),
        miss / max_abs(&aa),
        max_abs(&aa),
    );
    if symmetric {
        let (ab, ba) = (terms(&got[1], &a), terms(&got[0], &b));
        let scale = max_abs(&ab).max(max_abs(&ba));
        let skew = (sum(&ab) - sum(&ba)).abs();
        eprintln!(
            "{case}: ⟨a, H b⟩ {:.12e}, ⟨b, H a⟩ {:.12e}, skew {:.1e} of the largest term \
             {scale:.1e}",
            sum(&ab),
            sum(&ba),
            skew / scale,
        );
        assert!(
            skew <= SYMMETRY * scale,
            "{case}: ⟨a, H b⟩ against ⟨b, H a⟩ skew {skew:e}, over {SYMMETRY:e} of {scale:e}"
        );
    }
    assert!(
        miss <= DIFFERENCE * max_abs(&aa),
        "{case}: ⟨a, H a⟩ {:e} against the second difference {diff:e}, over {DIFFERENCE:e} of \
         {:e}",
        sum(&aa),
        max_abs(&aa)
    );
}

/// The gate's: the second difference along a alone, at `STEP`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn along_one_direction_the_uniform_product_is_the_second_difference() {
    symmetric_and_the_second_difference(&CASES[0], false);
}

/// Slow (`docs/testing.md`, "Slow cases"): two directions' products;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_product_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(&CASES[0], true);
}

/// Slow (`docs/testing.md`, "Slow cases"): a product's second difference;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_the_cation_the_uniform_product_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(&CASES[1], true);
}

/// Slow (`docs/testing.md`, "Slow cases"): a product's second difference;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_product_moving_the_rdms_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(&CASES[2], true);
}

/// The generator: each of [`CASES`]' second difference of E\[W\] along
/// its first direction, and E\[W\] at the point.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut cases = BTreeMap::new();
    for (key, case, (floor, rdms), step) in CASES {
        let ledger = ledger();
        let budget = ledger.budget("test");
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let (c, at) = load(case);
        let w = model_w(at.n);
        let a = direction(SEED, &at, c.act, rdms);
        // The line's five points.
        let stencil: Vec<Vec<ClassEnergies>> = [-2.0, -1.0, 0.0, 1.0, 2.0]
            .iter()
            .map(|&k| forward(&budget, &gpu, (&c, floor), &at.moved(&a, k * step)))
            .collect();
        for k in 0..Class::ALL.len() {
            let kept = stencil[2][0].classes[k].dropped;
            for got in &stencil {
                assert!(
                    got.iter().all(|e| e.classes[k].dropped == kept),
                    "{key} {:?}: a point of the stencil drops other than the base's {kept} modes",
                    Class::ALL[k]
                );
            }
        }
        let f: Vec<f64> = stencil.iter().map(|g| e_w(g, &w)).collect();
        let h = step;
        // Stays: over (12 h) h, not `SECOND_5.accumulate`'s 12 h², other last bits.
        let second = (-f[0] + 16.0 * f[1] - 30.0 * f[2] + 16.0 * f[3] - f[4]) / (12.0 * h * h);
        println!(
            "{key}: E[W] {:e}, second difference {second:.12e} at the step {step:e}",
            f[2]
        );
        cases.insert(
            key.to_owned(),
            fd::Case {
                value: vec![f[2]],
                difference: vec![vec![second]],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
