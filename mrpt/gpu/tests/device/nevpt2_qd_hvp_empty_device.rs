//! `fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_partnered`'s
//! ray's limit through the couplings on GPU 0 (tier 4; `qd_hvp`'s "Empty
//! perturbers"), at two roots on a symmetric point: `qd_nevpt2/`'s
//! `h2co_ccpvdz_sa2` (`mrpt/gpu/tests/data/README.md`, "`qd_nevpt2/`") as
//! the golden carries it, its orbitals neither mixed nor B and the `h1e_v`
//! skewed (`common::qd_point`'s "The points are moved off their symmetric
//! ones" is what this case keeps). There tuples are empty for both roots,
//! |N| ≤ 1e-14 in both kets, and a random direction u of B, every other
//! input held, populates them at second order (2182 a ket, the same in
//! both). `h6_631g_sa2`, the first choice, has no tuple empty at either
//! root there. Every input is a committed golden or host-seeded, so nothing
//! depends on a backend's eigensolver or generator.
//!
//! - **The ray's limit against the committed second difference**: at W = v
//!   vᵀ, v a fixed random unit vector over the states, ½ ⟨u, HVP u⟩ of E[W]
//!   = Σ_MN W_MN C_MN, the product's bars paired with u, against the
//!   nine-point second difference of E[W] along u, halved
//!   (`tests/data/nevpt2_qd_hvp_empty_device_fd.json`, the generator
//!   below), within 1e-7 of the largest class energy over the n² elements
//!   (`docs/nevpt2_hessian.md`, "The bars", the ray's-limit row); E[W] at
//!   the point its guard within 1e-12. Each ket's report names populated
//!   empty tuples, and the couplings' share, `coupling_k6`, is above ten
//!   times that bar, so the case fails if the couplings' T̄ T^uu is left
//!   out. The second difference is taken at k = `TAKEN.h`, where its ladder
//!   against k / 2 settles (the generator prints the ladder); its truncation
//!   is `k⁸ E⁽¹⁰⁾ / 3150`, its rounding `~ 6.5 σ_E / k²`, and its smallest
//!   step keeps every populated tuple's t² N^uu above the guard.
//! - **Linear in W**: the product at v vᵀ plus the product at a fixed
//!   random symmetric W against the product at their sum, every bar within
//!   1e-10 of the largest, and `coupling_k6` within 1e-10 of its own (L is
//!   linear in W, and the populated set does not depend on W).
//! - **Pooled, to the bit**: `sc_effective_hamiltonian_hvp_pooled` on a
//!   `HeldPool` of `sc_effective_hamiltonian_hvp_pool`'s slabs against the
//!   `Vec` form at v vᵀ along u, with 2u its partner (proportional, so
//!   scored and accepted): every element's norm and energy, every bar and
//!   the report bitwise equal, the one arithmetic in the one order, and
//!   every slab back in the pool after the call.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, direction, forward, functional,
    ledger, must, terms,
};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Part, part, part_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::integrals::{Counts, MoBlocks};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_mrpt::nevpt2::qd_hvp::{
    QdEmptyReport, sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_pool,
    sc_effective_hamiltonian_hvp_pooled, sc_effective_hamiltonian_hvp_scratch,
};
use fb_mrpt::nevpt2::sc::{ClassEnergies, EnergyInputs};
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;

use crate::common;

const TEST: &str = "nevpt2_qd_hvp_empty_device";
/// The second difference's step, the W's seed and the directions' (u the
/// first; the second is unused, held for `fd::Taken`'s shape).
const TAKEN: fd::Taken = fd::Taken {
    h: 7.812_5e-3,
    seed: 40_630,
    directions: [40_631, 40_632],
};
/// The case.
const CASE: &str = "h2co_ccpvdz_sa2";
/// ½ ⟨u, HVP u⟩ against the second difference, of the largest class energy.
const SECOND: f64 = 1e-7;
/// The couplings' share is above this many of that bar.
const VISIBLE: f64 = 10.0;
/// E[W] at the point against the stored one, absolute.
const GUARD: f64 = 1e-12;
/// The product's linearity in W, relative to the largest bar.
const EXACT: f64 = 1e-10;

/// The case at its golden point, unmoved: `common::qd_point::load` without
/// its `mix` and `skew`.
fn unmoved(name: &str) -> (Counts, Point) {
    let dir = case_dir(name);
    let (aa_shape, _) = must(&dir, "B_aa");
    let (cv_shape, _) = must(&dir, "B_cv");
    let c = Counts {
        aux: aa_shape[0],
        core: cv_shape[1],
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let n = must(&dir, "casci_energies").0[0];
    let mut fields: Vec<Vec<f64>> = SHARED.iter().map(|f| must(&dir, f).1).collect();
    for p in 0..n * n {
        let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
        fields.extend(RDMS.iter().map(|k| must(&pair, k).1));
    }
    let (nc, a, nv, q) = (c.core, c.act, c.virt, c.aux);
    let n_mo = nc + a + nv;
    let mut b = vec![0.0; n_mo * n_mo * q];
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
                    b[((x0 + x) * n_mo + y0 + y) * q + l] = data[(l * nx + x) * ny + y];
                }
            }
        }
    }
    (c, Point { n, fields, b })
}

/// The two W's over `n` states: v vᵀ, v a fixed random unit vector, and a
/// fixed random symmetric W.
fn weights(n: usize) -> [Vec<f64>; 2] {
    let v = fd::direction(TAKEN.seed + 1, n);
    let projector = (0..n * n).map(|k| v[k / n] * v[k % n]).collect();
    let a = fd::direction(TAKEN.seed, n * n);
    let symmetric = (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect();
    [projector, symmetric]
}

/// u: `common::qd_point::direction`'s B of `TAKEN`'s first seed, every
/// other input held. A direction that also moves the RDMs populates the
/// point's null-norm tuples (`docs/nevpt2_hessian.md`, "SC") at
/// first order, and E[W] along it is smooth only within about 3e-5
/// (`cpp-final`'s case took a B line for the same reason).
fn along_b(at: &Point) -> Point {
    let mut u = direction(TAKEN.directions[0], at);
    u.fields.iter_mut().flatten().for_each(|x| *x = 0.0);
    u
}

/// The key of the reference.
fn key() -> String {
    format!("{CASE}/projector")
}

/// The product at `p` and `w` along `d`, with `partner` its partner if
/// any, its rows on `pool` if given (the pooled form) else `Vec`s: the
/// elements, the bars laid as `Point`'s fields (the shared fields' from
/// the first state's set, each state's own RDMs' from its own, each
/// ordered pair's transition dm1, dm2 and dm3 as handed to the callback)
/// and Λ, and the direction's report.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, pooled or not"
)]
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    d: &Point,
    (partner, pool): (Option<&Point>, Option<&HeldPool>),
) -> (Vec<ClassEnergies>, Bars, QdEmptyReport) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let other = partner.map(|v| OnCard::new(budget, stream, c, v));
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let (dev, pinned) = sc_effective_hamiltonian_hvp_scratch(c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: BTreeMap<(usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
    let (elements, mut reports) = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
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
        let pairs = card.pairs(p);
        let dot_pairs: Vec<EnergyInputs<'_>> = dot.pairs(d);
        let directions: [(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]); 1] =
            [(&dot.blocks, &dot_pairs[..])];
        let other_pairs: Option<Vec<EnergyInputs<'_>>> =
            other.as_ref().zip(partner).map(|(o, v)| o.pairs(v));
        let partners: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = other
            .as_ref()
            .zip(other_pairs.as_ref())
            .map(|(o, ps)| (&o.blocks, &ps[..]))
            .into_iter()
            .collect();
        let len = p.b.len();
        let mut lambdas = [part_mut(&mut lambda, 0, len)];
        let transition = |_, bra, ket, rdms: [Part<'_, f64>; 3]| {
            let got: Vec<Vec<f64>> = rdms
                .iter()
                .map(|r| download(budget, 0, stream, r).unwrap())
                .collect();
            assert!(
                handed.insert((bra, ket), got).is_none(),
                "({bra}, {ket}) twice"
            );
            Ok(())
        };
        match pool {
            None => sc_effective_hamiltonian_hvp_partnered(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                &directions,
                &partners,
                &mut bars,
                (&mut lambdas, 0),
                transition,
                &mut host,
                &mut work,
            ),
            Some(pool) => sc_effective_hamiltonian_hvp_pooled(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                &directions,
                &partners,
                &mut bars,
                (&mut lambdas, 0),
                transition,
                &mut host,
                &mut work,
                pool,
            ),
        }
        .unwrap()
    };
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for (f, field) in fields.iter_mut().enumerate().take(5) {
        *field = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5].clone_from(&cores[0]);
    fields[6].clone_from(&virts[0]);
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for (&(bra, ket), got) in &handed {
        for (k, bar) in got.iter().enumerate() {
            fields[p.rdm(bra, ket, k)].clone_from(bar);
        }
    }
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    assert_eq!(reports.len(), 1, "one report for one direction");
    (elements, Bars { fields, lambda }, reports.remove(0))
}

/// The largest |class energy| over `elements`.
fn largest_class(elements: &[ClassEnergies]) -> f64 {
    elements
        .iter()
        .flat_map(|e| e.classes.iter())
        .fold(0.0_f64, |m, x| m.max(x.energy.abs()))
}

/// Every bar of `b`, fields then Λ.
fn all(b: &Bars) -> impl Iterator<Item = f64> + '_ {
    b.fields.iter().flatten().chain(&b.lambda).copied()
}

/// Each ket's populated empty tuples, by class.
fn populated(report: &QdEmptyReport) -> Vec<Vec<usize>> {
    report
        .kets
        .iter()
        .map(|k| k.populated.iter().map(Vec::len).collect())
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rays_limit_through_the_couplings_matches_the_second_difference() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = unmoved(CASE);
    let reference = fd::read(TEST, &TAKEN, &key());
    let [w, _] = weights(at.n);
    let ahead = forward(&budget, &gpu, &c, &at);
    fd::guard(TEST, &reference, &[functional(&ahead, &w)], GUARD);
    let scale = largest_class(&ahead);
    let u = along_b(&at);

    let start = Instant::now();
    let (_, bars, report) = product(&budget, &gpu, &c, (&at, &w), &u, (None, None));
    let counts = populated(&report);
    eprintln!(
        "one product: {:.3} s; populated per ket by class {counts:?}, coupling_k6 {:.6e}",
        start.elapsed().as_secs_f64(),
        report.coupling_k6
    );
    for (k, ket) in counts.iter().enumerate() {
        assert!(
            ket.iter().sum::<usize>() > 0,
            "u populates none of ket {k}'s empty tuples"
        );
    }
    let half = 0.5 * terms(&bars, &u).iter().sum::<f64>();
    let diff = reference.difference[0][0];
    let off = (half - diff).abs();
    let bar = SECOND * scale;
    eprintln!(
        "E[W] along u: ½ ⟨u, HVP u⟩ {half:.12e}, second difference {diff:.12e}, off {off:.1e} \
         of the largest class energy {scale:.1e}; |coupling_k6| {:.3e}, {:.1e} bars",
        report.coupling_k6.abs(),
        report.coupling_k6.abs() / bar
    );
    assert!(
        off <= bar,
        "½ ⟨u, HVP u⟩ is {off:e} off the second difference, past {SECOND:e} of {scale:e}"
    );
    assert!(
        report.coupling_k6.abs() > VISIBLE * bar,
        "the couplings' share {:e} is not above {VISIBLE} bars of {bar:e}",
        report.coupling_k6
    );
}

/// Slow: `the_rays_limit_through_the_couplings_matches_the_second_difference` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_product_is_linear_in_w() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = unmoved(CASE);
    let u = along_b(&at);
    let [a, b] = weights(at.n);
    let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let [x, y, z] = [&a, &b, &sum].map(|w| product(&budget, &gpu, &c, (&at, w), &u, (None, None)));
    for (name, r) in [("v vᵀ", &x.2), ("symmetric", &y.2), ("sum", &z.2)] {
        eprintln!(
            "{name}: populated {:?}, coupling_k6 {:.6e}",
            populated(r),
            r.coupling_k6
        );
    }
    assert_eq!(
        populated(&x.2),
        populated(&z.2),
        "the populated set moved with W"
    );
    let top = all(&z.1).fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = all(&x.1)
        .zip(all(&y.1))
        .zip(all(&z.1))
        .fold(0.0_f64, |m, ((x, y), z)| m.max((x + y - z).abs()));
    let k6 = (x.2.coupling_k6 + y.2.coupling_k6 - z.2.coupling_k6).abs();
    eprintln!(
        "linearity: {worst:.1e} of the largest bar {top:.1e}; coupling_k6 {k6:.1e} of {:.1e}",
        z.2.coupling_k6.abs()
    );
    assert!(
        k6 <= EXACT * z.2.coupling_k6.abs(),
        "coupling_k6 at the sum is {k6:e} off the sum of the shares"
    );
    assert!(top > 0.0, "the product has no bar");
    assert!(
        worst <= EXACT * top,
        "the product at the sum is {worst:e} off the sum of the products, past {EXACT:e} of \
         {top:e}"
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): the product over every ray, pooled
/// and alone;
/// `the_rays_limit_through_the_couplings_matches_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pooled_product_is_the_vec_products_to_the_bit() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = unmoved(CASE);
    let [w, _] = weights(at.n);
    let u = along_b(&at);
    let mut v = along_b(&at);
    v.fields.iter_mut().flatten().for_each(|x| *x *= 2.0);
    v.b.iter_mut().for_each(|x| *x *= 2.0);
    let slabs: Vec<usize> = sc_effective_hamiltonian_hvp_pool(&c, at.n).collect();
    let pool = HeldPool::new(slabs.iter().map(|&len| budget.heap::<f64>(len)).collect());
    let (vec_elements, vec_bars, vec_report) =
        product(&budget, &gpu, &c, (&at, &w), &u, (Some(&v), None));
    let (elements, bars, report) =
        product(&budget, &gpu, &c, (&at, &w), &u, (Some(&v), Some(&pool)));
    eprintln!(
        "{} slabs, {} doubles; populated per ket by class {:?}, partner defects {:?}",
        slabs.len(),
        slabs.iter().sum::<usize>(),
        populated(&report),
        report
            .kets
            .iter()
            .map(|k| k.defects.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        populated(&report).iter().flatten().sum::<usize>() > 0,
        "u populates an empty tuple, so the rays and the partner's scores are walked"
    );
    assert_eq!(pool.free(), slabs.len(), "every slab is back in the pool");
    let bits = |x: f64| x.to_bits();
    for (k, (a, b)) in elements.iter().zip(&vec_elements).enumerate() {
        for (class, (x, y)) in a.classes.iter().zip(&b.classes).enumerate() {
            assert_eq!(
                (bits(x.norm), bits(x.energy)),
                (bits(y.norm), bits(y.energy)),
                "element {k}'s class {class}'s norm and energy"
            );
        }
    }
    let (got, want): (Vec<u64>, Vec<u64>) =
        all(&bars).map(bits).zip(all(&vec_bars).map(bits)).unzip();
    assert_eq!(got.len(), want.len(), "the bars' lengths");
    let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(off, 0, "{off} bars differ from the Vec form's");
    assert_eq!(report, vec_report, "the report");
}

/// Writes `tests/data/nevpt2_qd_hvp_empty_device_fd.json`
/// (`fd::command(TEST)`): the nine-point second difference of E[W] =
/// Σ_MN W_MN C_MN at W = v vᵀ along u at `TAKEN.h`, halved, and E[W] at the
/// point, its guard (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = unmoved(CASE);
    let [w, _] = weights(at.n);
    let u = along_b(&at);
    let e = |p: &Point| functional(&forward(&budget, &gpu, &c, p), &w);
    let start = Instant::now();
    let first = e(&at.moved(&u, TAKEN.h));
    eprintln!(
        "one evaluation: {:.3} s, E[W] at h {first:.12e}; seventeen to come",
        start.elapsed().as_secs_f64()
    );
    let at_step = |k: f64| -> f64 {
        let f: Vec<f64> = (-4..=4)
            .map(|t| e(&at.moved(&u, f64::from(t) * k)))
            .collect();
        let pair = |j: usize| f[4 - j] + f[4 + j];
        // The nine-point second difference: `fb_core::stencil` has none.
        (-9.0 * pair(4) + 128.0 * pair(3) - 1008.0 * pair(2) + 8064.0 * pair(1) - 14350.0 * f[4])
            / (10080.0 * k * k)
    };
    // The stencil's weights are half the second derivative's.
    let ladder: Vec<f64> = (0..4)
        .map(|j| at_step(TAKEN.h * 4.0 / f64::from(1 << j)))
        .collect();
    for (j, x) in ladder.iter().enumerate() {
        eprintln!("E[W]: half the second difference at 4h / 2^{j}: {x:.12e}");
    }
    let one = ladder[2];
    let mut cases = BTreeMap::new();
    cases.insert(
        key(),
        fd::Case {
            value: vec![e(&at)],
            difference: vec![vec![one]],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
