//! `fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp` on GPU 0 (tier
//! 4), on `qd_nevpt2/`'s `h6_631g_sa2` (`mcscf/gpu/tests/data/README.md`,
//! "`qd_nevpt2/`"), at the point `nevpt2_qd_adjoint_device.rs` checks its
//! reverse pass at: the core and virtual orbitals mixed by a fixed random
//! rotation, and B and the three `h1e_v` displaced by a fixed random 1e-2
//! off the symmetric point, so no perturber is empty or of rounding norm
//! (that module's "The points are moved off their symmetric ones"). Every
//! input is the golden's moved by host-seeded amounts, so nothing depends
//! on a backend's eigensolver or generator.
//!
//! - **The products against the five-point difference of the reverse
//!   pass's bars**, at two W: a state's projector u uᵀ, u a fixed random
//!   unit vector, and a fixed random symmetric W. Along two random
//!   directions d_a, each moving every shared field, every state's own
//!   RDMs, every ordered pair's transition dm1, dm2 and dm3 and every
//!   element of B, ⟨d_b, HVP d_a⟩, the field-by-field products of the
//!   product's bars with d_b (the transition bars those handed to the
//!   callback), against the committed difference of ⟨bars(x + t d_a), d_b⟩
//!   (`tests/data/nevpt2_qd_hvp_device_fd.json`, the generator below),
//!   within 1e-7 of the largest term: the difference's truncation `h⁴
//!   f⁽⁵⁾ / 30` and its rounding `~ ε |f| / h` at h = 3.90625e-6, measured
//!   at most 1.0e-9 against largest terms of 1.2 and more (RTX 3080). L at the
//!   point is the guard, within 1e-12, and the returned elements are
//!   `sc_effective_hamiltonian`'s within 1e-12.
//! - **Symmetric in its two directions**, ⟨d_1, HVP d_0⟩ against ⟨d_0, HVP
//!   d_1⟩ within 1e-10 of the largest term: the product's two terms are
//!   exact (`qd_hvp`'s "Exact by degree, not a difference"), so only
//!   rounding separates them.
//! - **Linear in W**: the product at the projector plus the product at the
//!   symmetric W against the product at their sum, every bar within 1e-10
//!   of the largest.
//! - **At one root and W = 1** the call is `class_energies_hvp`: on each of
//!   `h6_631g_sa2`'s roots alone, every bar within 1e-10 of the largest of
//!   `class_energies_hvp`'s, and the energies within 1e-12.
//! - **The partnered entry point** is the call: with no empty perturber,
//!   `sc_effective_hamiltonian_hvp_partnered` with no partner and with
//!   `TAKEN`'s second direction as the partner gives
//!   `sc_effective_hamiltonian_hvp`'s elements and bars to the last bit,
//!   and a report a direction whose defects are empty, or zero with the
//!   partner; a partner count other than none or one a direction is
//!   `InvalidConfig`.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;

use common::fd;
use common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, direction, forward, functional, ledger, load,
    terms,
};
use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::qd_hvp::{
    QdEmptyReport, sc_effective_hamiltonian_hvp, sc_effective_hamiltonian_hvp_partnered,
    sc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::{
    EnergyBars, sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::nevpt2::sc_hvp::{class_energies_hvp, class_energies_hvp_scratch};

const TEST: &str = "nevpt2_qd_hvp_device";
/// The step, the data's seed (the W's) and the directions' the reference
/// was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 33_540,
    directions: [33_541, 33_542],
};
/// ⟨d_b, HVP d_a⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The product's symmetry and its linearity in W, relative to the largest
/// term or bar.
const EXACT: f64 = 1e-10;
/// L at the point against the stored one, and the elements against the
/// forward's.
const GUARD: f64 = 1e-12;
/// At one root and W = 1 against `class_energies_hvp`, relative to its
/// largest bar.
const ONE_ROOT: f64 = 1e-10;
/// The case.
const CASE: &str = "h6_631g_sa2";

/// them.
type Set = (Vec<DeviceBuf<f64>>, Vec<usize>);
/// Each ordered pair's handed transition dm1, dm2 and dm3 bars.
type Handed = BTreeMap<(usize, usize), Vec<Vec<f64>>>;

/// The two W's the products are taken at over `n` states: a state's
/// projector u uᵀ, u a fixed random unit vector, and a fixed random
/// symmetric W, each with its reference's key.
fn weights(n: usize) -> [(String, Vec<f64>); 2] {
    let u = fd::direction(TAKEN.seed + 1, n);
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    let projector = (0..n * n)
        .map(|k| u[k / n] * u[k % n] / (norm * norm))
        .collect();
    let a = fd::direction(TAKEN.seed, n * n);
    let symmetric = (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect();
    [
        (format!("{CASE}/projector"), projector),
        (format!("{CASE}/symmetric"), symmetric),
    ]
}

/// One state set's bars, laid on `bufs` (h1e, h2e, the three `h1e_v`,
/// then the five RDMs') and the host's orbital energies.
fn energy_bars<'a>(
    (bufs, lens): &'a mut (Vec<DeviceBuf<f64>>, Vec<usize>),
    e_core: &'a mut Vec<f64>,
    e_virt: &'a mut Vec<f64>,
) -> EnergyBars<'a> {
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
}

/// One direction's bars read back, laid as `Point`'s fields: the shared
/// fields' from the first of `sets`, each state's own RDMs' from its own,
/// each ordered pair's transition dm1, dm2 and dm3 from `handed`.
fn read_back(
    budget: &Budget<'_>,
    stream: &Stream,
    p: &Point,
    (sets, cores, virts): (&[Set], &[Vec<f64>], &[Vec<f64>]),
    handed: &Handed,
    lambda: &DeviceBuf<f64>,
) -> Bars {
    let n = p.n;
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for f in 0..5 {
        fields[f] = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5] = cores[0].clone();
    fields[6] = virts[0].clone();
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for (&(bra, ket), got) in handed {
        for (k, bar) in got.iter().enumerate() {
            fields[p.rdm(bra, ket, k)] = bar.clone();
        }
    }
    let lambda = download(budget, 0, stream, &part(lambda, 0, p.b.len())).unwrap();
    Bars { fields, lambda }
}

/// `sc_effective_hamiltonian_adjoint` at `p` and `w`: the bars.
fn adjoint(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point, w: &[f64]) -> Bars {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let (dev, pinned) = sc_effective_hamiltonian_adjoint_scratch(c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed = BTreeMap::new();
    {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (e_core, e_virt))| energy_bars(set, e_core, e_virt))
            .collect();
        let pairs = card.pairs(p);
        let len = p.b.len();
        sc_effective_hamiltonian_adjoint(
            gpu,
            c,
            &card.blocks,
            &pairs,
            w,
            Batch::Width(0),
            &mut bars,
            (&mut part_mut(&mut lambda, 0, len), 0),
            |bra, ket, rdms| {
                let got: Vec<Vec<f64>> = rdms
                    .iter()
                    .map(|r| download(budget, 0, stream, r).unwrap())
                    .collect();
                assert!(
                    handed.insert((bra, ket), got).is_none(),
                    "({bra}, {ket}) twice"
                );
                Ok(())
            },
            &mut host,
            &mut work,
        )
        .unwrap();
    }
    read_back(budget, stream, p, (&sets, &cores, &virts), &handed, &lambda)
}

/// Which entry point [`product`] calls.
#[derive(Clone, Copy)]
enum Call<'a> {
    /// `sc_effective_hamiltonian_hvp`.
    Qd,
    /// At one state, `class_energies_hvp` along each direction.
    OneRoot,
    /// `sc_effective_hamiltonian_hvp_partnered` with these partners.
    Partnered(&'a [Point]),
}

/// `sc_effective_hamiltonian_hvp` at `p` and `w` along `dirs`, or, at one
/// state and `one_root`, `class_energies_hvp` along each: the elements and
/// each direction's bars.
fn hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    dirs: &[Point],
    one_root: bool,
) -> (Vec<ClassEnergies>, Vec<Bars>) {
    let call = if one_root { Call::OneRoot } else { Call::Qd };
    let (elements, bars, _) = product(budget, gpu, c, (p, w), dirs, call).unwrap();
    (elements, bars)
}

/// The product at `p` and `w` along `dirs` by `call`: the elements, each
/// direction's bars and, from the partnered call, each direction's report.
#[allow(
    clippy::too_many_lines,
    reason = "the inputs on the card, the three calls and the bars read back"
)]
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    dirs: &[Point],
    call: Call<'_>,
) -> Result<(Vec<ClassEnergies>, Vec<Bars>, Vec<QdEmptyReport>)> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let cards: Vec<OnCard> = dirs
        .iter()
        .map(|d| OnCard::new(budget, stream, c, d))
        .collect();
    let partners = match call {
        Call::Partnered(v) => v,
        _ => &[],
    };
    let partner_cards: Vec<OnCard> = partners
        .iter()
        .map(|d| OnCard::new(budget, stream, c, d))
        .collect();
    let one_root = matches!(call, Call::OneRoot);
    let (n, m) = (p.n, dirs.len());
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..m * n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; m * n];
    let mut virts = vec![vec![0.0; c.virt]; m * n];
    let mut lambdas: Vec<DeviceBuf<f64>> = (0..m)
        .map(|_| upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap())
        .collect();
    let (dev, pinned) = if one_root {
        class_energies_hvp_scratch(c, Batch::Width(0))
    } else {
        sc_effective_hamiltonian_hvp_scratch(c, Batch::Width(0))
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: Vec<Handed> = vec![BTreeMap::new(); m];
    let mut reports = Vec::new();
    let elements = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (e_core, e_virt))| energy_bars(set, e_core, e_virt))
            .collect();
        let pairs = card.pairs(p);
        let dot_pairs: Vec<Vec<EnergyInputs<'_>>> =
            cards.iter().zip(dirs).map(|(k, d)| k.pairs(d)).collect();
        let partner_pairs: Vec<Vec<EnergyInputs<'_>>> = partner_cards
            .iter()
            .zip(partners)
            .map(|(k, d)| k.pairs(d))
            .collect();
        if one_root {
            let mut got = Vec::new();
            for (u, (k, d)) in cards.iter().zip(&dot_pairs).enumerate() {
                got = vec![
                    class_energies_hvp(
                        gpu,
                        c,
                        &card.blocks,
                        &pairs[0],
                        (&k.blocks, &d[0]),
                        Batch::Width(0),
                        &mut bars[u],
                        (&mut lambdas[u], 0),
                        &mut host,
                        &mut work,
                    )
                    .unwrap(),
                ];
            }
            got
        } else {
            let directions: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = cards
                .iter()
                .zip(&dot_pairs)
                .map(|(k, d)| (&k.blocks, &d[..]))
                .collect();
            let given: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = partner_cards
                .iter()
                .zip(&partner_pairs)
                .map(|(k, d)| (&k.blocks, &d[..]))
                .collect();
            let keep = |u: usize,
                        bra: usize,
                        ket: usize,
                        rdms: [fb_core_gpu::device::Part<'_, f64>; 3]| {
                let got: Vec<Vec<f64>> = rdms
                    .iter()
                    .map(|r| download(budget, 0, stream, r).unwrap())
                    .collect();
                assert!(
                    handed[u].insert((bra, ket), got).is_none(),
                    "({u}, {bra}, {ket}) twice"
                );
                Ok(())
            };
            if let Call::Partnered(_) = call {
                let (elements, got) = sc_effective_hamiltonian_hvp_partnered(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs,
                    w,
                    Batch::Width(0),
                    &directions,
                    &given,
                    &mut bars,
                    (&mut lambdas[..], 0),
                    keep,
                    &mut host,
                    &mut work,
                )?;
                reports = got;
                elements
            } else {
                sc_effective_hamiltonian_hvp(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs,
                    w,
                    Batch::Width(0),
                    &directions,
                    &mut bars,
                    (&mut lambdas[..], 0),
                    keep,
                    &mut host,
                    &mut work,
                )?
            }
        }
    };
    let bars = (0..m)
        .map(|u| {
            let at = u * n..(u + 1) * n;
            read_back(
                budget,
                stream,
                p,
                (&sets[at.clone()], &cores[at.clone()], &virts[at]),
                &handed[u],
                &lambdas[u],
            )
        })
        .collect();
    Ok((elements, bars, reports))
}

/// Every bar of `b`, fields then Λ.
fn all(b: &Bars) -> impl Iterator<Item = f64> + '_ {
    b.fields.iter().flatten().chain(&b.lambda).copied()
}

/// The largest |x| of `xs`.
fn largest(xs: impl Iterator<Item = f64>) -> f64 {
    xs.fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Slow: `at_one_root_and_unit_weight_it_is_class_energies_hvp` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_match_the_difference_of_the_bars_and_are_symmetric() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let dirs: Vec<Point> = TAKEN
        .directions
        .iter()
        .map(|&s| direction(s, &at))
        .collect();
    let ahead = forward(&budget, &gpu, &c, &at);
    for (key, w) in weights(at.n) {
        let reference = fd::read(TEST, &TAKEN, &key);
        let (got, bars) = hvp(&budget, &gpu, &c, (&at, &w), &dirs, false);
        for (k, (g, f)) in got.iter().zip(&ahead).enumerate() {
            for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                let (dn, de) = (x.norm - y.norm, x.energy - y.energy);
                assert!(
                    dn.abs() <= GUARD && de.abs() <= GUARD,
                    "{key} element {k} class {class}: {dn:e}, {de:e} off the forward's"
                );
            }
        }
        fd::guard(TEST, &reference, &[functional(&got, &w)], GUARD);
        let mut pairing = [[(0.0, 0.0); 2]; 2];
        for (a, bar) in bars.iter().enumerate() {
            for (b, d) in dirs.iter().enumerate() {
                let t = terms(bar, d);
                let sum: f64 = t.iter().sum();
                let top = largest(t.iter().copied());
                let diff = reference.difference[a][b];
                let off = (sum - diff).abs();
                eprintln!(
                    "{key} ⟨d_{b}, HVP d_{a}⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} \
                     of the largest term {top:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * top,
                    "{key} ⟨d_{b}, HVP d_{a}⟩ is {off:e} off the difference, past {DIFFERENCE:e} \
                     of {top:e}"
                );
                pairing[a][b] = (sum, top);
            }
        }
        let ((x, tx), (y, ty)) = (pairing[0][1], pairing[1][0]);
        let off = (x - y).abs();
        eprintln!(
            "{key} symmetry: {off:.1e} of the largest term {:.1e}",
            tx.max(ty)
        );
        assert!(
            off <= EXACT * tx.max(ty),
            "{key}: ⟨d_1, HVP d_0⟩ and ⟨d_0, HVP d_1⟩ differ by {off:e}"
        );
    }
}

/// Slow: `at_one_root_and_unit_weight_it_is_class_energies_hvp` is its fast representative.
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
    let (c, at) = load(CASE);
    let dirs = [direction(TAKEN.directions[0], &at)];
    let [(_, a), (_, b)] = weights(at.n);
    let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let [x, y, z] = [&a, &b, &sum].map(|w| hvp(&budget, &gpu, &c, (&at, w), &dirs, false).1);
    let top = largest(all(&z[0]));
    let worst = largest(
        all(&x[0])
            .zip(all(&y[0]))
            .zip(all(&z[0]))
            .map(|((x, y), z)| x + y - z),
    );
    eprintln!("linearity: {worst:.1e} of the largest bar {top:.1e}");
    assert!(top > 0.0, "the product has no bar");
    assert!(
        worst <= EXACT * top,
        "the product at the sum is {worst:e} off the sum of the products"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_and_unit_weight_it_is_class_energies_hvp() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    for root in 0..at.n {
        // The root's own entry alone, as a one-state point.
        let mut fields = at.fields[..SHARED.len()].to_vec();
        fields.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(root, root, k)].clone()));
        let one = Point {
            n: 1,
            fields,
            b: at.b.clone(),
        };
        let dirs: Vec<Point> = TAKEN
            .directions
            .iter()
            .map(|&s| direction(s, &one))
            .collect();
        let (got, bars) = hvp(&budget, &gpu, &c, (&one, &[1.0]), &dirs, false);
        for (u, d) in dirs.iter().enumerate() {
            let (want, wanted) = hvp(
                &budget,
                &gpu,
                &c,
                (&one, &[1.0]),
                std::slice::from_ref(d),
                true,
            );
            for (class, (x, y)) in got[0].classes.iter().zip(&want[0].classes).enumerate() {
                let de = x.energy - y.energy;
                assert!(
                    de.abs() <= GUARD,
                    "root {root} class {class}: energy {de:e} off"
                );
            }
            let top = largest(all(&wanted[0]));
            let worst = largest(all(&bars[u]).zip(all(&wanted[0])).map(|(x, y)| x - y));
            eprintln!(
                "root {root} direction {u}: bars {worst:.1e} off class_energies_hvp's, of {top:.1e}"
            );
            assert!(top > 0.0, "root {root} has no bar");
            assert!(
                worst <= ONE_ROOT * top,
                "root {root} direction {u}: the bars are {worst:e} off class_energies_hvp's"
            );
        }
    }
}

/// Slow: `at_one_root_and_unit_weight_it_is_class_energies_hvp` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_no_empty_tuple_the_partnered_call_is_the_call() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let dirs = [direction(TAKEN.directions[0], &at)];
    let partner = [direction(TAKEN.directions[1], &at)];
    let [(_, w), _] = weights(at.n);
    let (want, wanted, _) = product(&budget, &gpu, &c, (&at, &w), &dirs, Call::Qd).unwrap();
    let bits = |b: &Bars| -> Vec<u64> { all(b).map(f64::to_bits).collect() };
    for (name, partners, slots) in [("no partner", &[][..], 0), ("a partner", &partner[..], 1)] {
        let (got, bars, reports) = product(
            &budget,
            &gpu,
            &c,
            (&at, &w),
            &dirs,
            Call::Partnered(partners),
        )
        .unwrap();
        eprintln!("{name}: {reports:?}");
        assert!(
            bits(&bars[0]) == bits(&wanted[0]),
            "{name}: the partnered call moved the bars"
        );
        for (k, (x, y)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                x.total.to_bits(),
                y.total.to_bits(),
                "{name}: element {k}: {} against {}",
                x.total,
                y.total
            );
        }
        // Every ket W weighs reports its kept perturbers' rounding bound.
        let rounding: Vec<_> = reports[0].kets.iter().map(|k| k.rounding).collect();
        assert!(rounding.iter().all(Option::is_some), "{name}: {rounding:?}");
        assert_eq!(
            reports,
            [QdEmptyReport {
                kets: (rounding.iter())
                    .map(|&rounding| EmptyReport {
                        defects: vec![0.0; slots],
                        rounding,
                        ..EmptyReport::default()
                    })
                    .collect(),
                coupling_defects: vec![0.0; slots],
                ..QdEmptyReport::default()
            }],
            "{name}: nothing is empty"
        );
    }

    let e = product(
        &budget,
        &gpu,
        &c,
        (&at, &w),
        &dirs,
        Call::Partnered(&[partner[0].clone(), partner[0].clone()]),
    )
    .err()
    .expect("two partners for one direction are refused");
    eprintln!("two partners for one direction: {e}");
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
}

/// Writes `tests/data/nevpt2_qd_hvp_device_fd.json` (`fd::command(TEST)`):
/// at each W, L at the point and the five-point difference at `TAKEN.h` of
/// ⟨bars(x + t d_a), d_b⟩ over `sc_effective_hamiltonian_adjoint`'s bars.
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
    let h = TAKEN.h;
    let (c, at) = load(CASE);
    let dirs: Vec<Point> = TAKEN
        .directions
        .iter()
        .map(|&s| direction(s, &at))
        .collect();
    let mut cases = BTreeMap::new();
    for (key, w) in weights(at.n) {
        let difference = dirs
            .iter()
            .map(|d_a| {
                let f: Vec<Vec<f64>> = [-2.0, -1.0, 1.0, 2.0]
                    .iter()
                    .map(|t| {
                        let bars = adjoint(&budget, &gpu, &c, &at.moved(d_a, t * h), &w);
                        dirs.iter()
                            .map(|d_b| terms(&bars, d_b).iter().sum())
                            .collect()
                    })
                    .collect();
                (0..dirs.len())
                    .map(|b| (f[0][b] - 8.0 * f[1][b] + 8.0 * f[2][b] - f[3][b]) / (12.0 * h))
                    .collect()
            })
            .collect();
        let value = vec![functional(&forward(&budget, &gpu, &c, &at), &w)];
        cases.insert(key, fd::Case { value, difference });
    }
    fd::write(TEST, &TAKEN, &cases);
}
