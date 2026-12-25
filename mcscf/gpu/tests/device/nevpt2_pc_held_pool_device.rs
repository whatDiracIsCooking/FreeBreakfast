//! `pc_adjoint::class_couplings_walk_pooled`, a walk's report on a
//! `HeldPool`'s slabs, on `h6_631g_sa2` at a seeded random non-symmetric
//! W̄ (tier 4).
//!
//! - `the_pooled_report_is_the_vec_report_to_the_bit`: per class with a
//!   solve, ket 0 with its bra, the own walk reported into `Vec`s and
//!   into the pool, then the fixed walk at each report over the kept S, K
//!   and S₁, reported the same two ways: every field of the two reports,
//!   and each walk's energy and couplings, the same bits. The same
//!   arithmetic, its U, V, M, M_Δ and rows held elsewhere: an own walk's
//!   pooled report holds nine slabs, its four d²-sized fields and its
//!   five rows. The fixed walks report U and V empty, and every slab is
//!   back in the pool once the reports drop.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::ops::Deref;

use crate::common;

use common::fd;
use common::qd_point::{OnCard, bar_buffers, ledger, load};
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::upload;
use fb_mcscf::nevpt2::hessian_product::pc_hessian_product_pool;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, HeldPool, class_couplings_walk, class_couplings_walk_pooled, matrices_len,
    pc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

/// The case.
const CASE: &str = "h6_631g_sa2";
/// W̄'s seed.
const SEED: u64 = 41_186;
/// A floor that drops real modes, so V and σ hold the dropped ones.
const FLOOR: f64 = 2e-3;
/// The slabs an own walk's pooled report holds with a bra: U, V, M and
/// M_Δ, then y, Δ, ȳ and the bra's y and ȳ.
const HELD: usize = 9;

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The bars over `bufs`, laid as `bar_buffers` lays them.
fn bars<'s>(
    (bufs, lens): (&'s mut [DeviceBuf<f64>], &[usize]),
    core: &'s mut [f64],
    virt: &'s mut [f64],
) -> EnergyBars<'s> {
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = bufs else {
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
        e_core: core,
        e_virt: virt,
    }
}

/// The two reports' fields, named, as bits.
fn fields<B: Deref<Target = [f64]>>(h: &Held<B>) -> Vec<(&'static str, Vec<u64>)> {
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect();
    vec![
        ("U", bits(&h.u)),
        ("λ", bits(&h.lambda)),
        ("V", bits(&h.v)),
        ("σ", bits(&h.sigma)),
        ("y", bits(&h.y)),
        ("Δ", bits(&h.delta)),
        ("ȳ", bits(&h.y_bar)),
        ("M", bits(&h.m)),
        ("M_Δ", bits(&h.m_delta)),
        ("the core bar", bits(&h.core_bar)),
        ("the virtual bar", bits(&h.virt_bar)),
        ("ys", bits(&h.ys)),
        ("ys_bar", bits(&h.ys_bar)),
    ]
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "per class the own walks, then the fixed walks, each two ways"
)]
fn the_pooled_report_is_the_vec_report_to_the_bit() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (c, at) = load(CASE);
    let n = at.n;
    let w = fd::direction(SEED, n * n);
    let idx = |i: usize, j: usize| i * n + j;
    let act = c.act;
    let plen = act.pow(2) + act.pow(4) + act.pow(6);
    let card = OnCard::new(&budget, stream, &c, &at);
    let pairs = card.pairs(&at);
    let (dev, pinned) =
        pc_effective_hamiltonian_adjoint_scratch(&c, n, Batch::Width(0), lwork(&gpu, &c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    // Two reports at once: the product's pool at two roots.
    let pool = HeldPool::new(
        pc_hessian_product_pool(&c, 2)
            .map(|len| budget.heap::<f64>(len))
            .collect(),
    );
    let slabs = pool.free();
    let (mut bufs, lens) = bar_buffers(&budget, stream, &at);
    let (mut core, mut virt) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let mut pair_bars = upload(&budget, 0, stream, &vec![0.0; (n - 1) * plen]).unwrap();
    let mut lambda = upload(&budget, 0, stream, &vec![0.0; at.b.len()]).unwrap();
    let j = 0;
    let bras: Vec<_> = (0..n)
        .filter(|&i| i != j)
        .map(|i| (&pairs[idx(j, i)], w[idx(i, j)]))
        .collect();
    let mut walked = 0;
    for &class in Class::ALL.iter().filter(|&&k| k != Class::Sijrs) {
        let name = format!("{CASE} {class:?} at floor {FLOOR:e}");
        let mats_len = matrices_len(class, &c);
        let mut mats = budget.device::<f64>(0, mats_len.max(1));
        let mut scrap = budget.device::<f64>(0, mats_len.max(1));
        let mut own = |keep: &mut DeviceBuf<f64>, pooled: bool, bufs: &mut [DeviceBuf<f64>]| {
            let mut bars = bars((bufs, &lens), &mut core, &mut virt);
            let keep = &mut part_mut(keep, 0, mats_len);
            let lambda = (&mut part_mut(&mut lambda, 0, at.b.len()), 0);
            let args = (&pairs[idx(j, j)], w[idx(j, j)]);
            if pooled {
                let (e, couplings, held) = class_couplings_walk_pooled(
                    &gpu,
                    class,
                    &c,
                    &card.blocks,
                    args,
                    &bras,
                    (Batch::Width(0), FLOOR),
                    None::<(&Held, _)>,
                    &mut bars,
                    &mut pair_bars,
                    lambda,
                    (Some(keep), &pool),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap();
                (e.energy, couplings, fields(&held), held.lambda.is_empty())
            } else {
                let (e, couplings, held) = class_couplings_walk(
                    &gpu,
                    class,
                    &c,
                    &card.blocks,
                    args,
                    &bras,
                    (Batch::Width(0), FLOOR),
                    None,
                    &mut bars,
                    &mut pair_bars,
                    lambda,
                    (Some(keep), true),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap();
                (e.energy, couplings, fields(&held), held.lambda.is_empty())
            }
        };
        let theirs = own(&mut mats, false, &mut bufs);
        let ours = own(&mut scrap, true, &mut bufs);
        if theirs.3 {
            continue;
        }
        walked += 1;
        let same = |what: &str, a: &[(&str, Vec<u64>)], b: &[(&str, Vec<u64>)]| {
            for ((field, x), (_, y)) in a.iter().zip(b) {
                assert!(
                    x == y,
                    "{name} {what}: the pooled report's {field} is not the Vec report's bits"
                );
            }
        };
        assert_eq!(
            theirs.0.to_bits(),
            ours.0.to_bits(),
            "{name}: the own walks' energies"
        );
        assert!(
            theirs
                .1
                .iter()
                .map(|x| x.to_bits())
                .eq(ours.1.iter().map(|x| x.to_bits())),
            "{name}: the own walks' couplings"
        );
        same("own walk", &theirs.2, &ours.2);

        // The fixed walk at the own walk's report, held as a Vec, then as
        // the pool's, each reported the same way.
        let (_, _, held) = class_couplings_walk(
            &gpu,
            class,
            &c,
            &card.blocks,
            (&pairs[idx(j, j)], w[idx(j, j)]),
            &bras,
            (Batch::Width(0), FLOOR),
            None,
            &mut bars((&mut bufs, &lens), &mut core, &mut virt),
            &mut pair_bars,
            (&mut part_mut(&mut lambda, 0, at.b.len()), 0),
            (None, true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
        let (_, _, pooled_held) = class_couplings_walk_pooled(
            &gpu,
            class,
            &c,
            &card.blocks,
            (&pairs[idx(j, j)], w[idx(j, j)]),
            &bras,
            (Batch::Width(0), FLOOR),
            None::<(&Held, _)>,
            &mut bars((&mut bufs, &lens), &mut core, &mut virt),
            &mut pair_bars,
            (&mut part_mut(&mut lambda, 0, at.b.len()), 0),
            (None, &pool),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
        assert_eq!(
            pool.free(),
            slabs - HELD,
            "{name}: one own walk's report holds nine slabs"
        );
        let kept = part(&mats, 0, mats_len);
        let (fe, fc, fixed) = class_couplings_walk(
            &gpu,
            class,
            &c,
            &card.blocks,
            (&pairs[idx(j, j)], w[idx(j, j)]),
            &bras,
            (Batch::Width(0), FLOOR),
            Some((&held, Some(part(&kept, 0, mats_len)))),
            &mut bars((&mut bufs, &lens), &mut core, &mut virt),
            &mut pair_bars,
            (&mut part_mut(&mut lambda, 0, at.b.len()), 0),
            (None, true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
        let (pe, pc, pooled_fixed) = class_couplings_walk_pooled(
            &gpu,
            class,
            &c,
            &card.blocks,
            (&pairs[idx(j, j)], w[idx(j, j)]),
            &bras,
            (Batch::Width(0), FLOOR),
            Some((&pooled_held, Some(part(&kept, 0, mats_len)))),
            &mut bars((&mut bufs, &lens), &mut core, &mut virt),
            &mut pair_bars,
            (&mut part_mut(&mut lambda, 0, at.b.len()), 0),
            (None, &pool),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
        assert!(
            fixed.u.is_empty() && fixed.v.is_empty() && pooled_fixed.u.is_empty(),
            "{name}: a fixed walk reports U and V empty"
        );
        assert_eq!(
            fe.energy.to_bits(),
            pe.energy.to_bits(),
            "{name}: the fixed walks' energies"
        );
        assert!(
            fc.iter()
                .map(|x| x.to_bits())
                .eq(pc.iter().map(|x| x.to_bits())),
            "{name}: the fixed walks' couplings"
        );
        same("fixed walk", &fields(&fixed), &fields(&pooled_fixed));
        drop((pooled_held, pooled_fixed));
        assert_eq!(pool.free(), slabs, "{name}: every slab is back in the pool");
    }
    assert!(walked > 0, "{CASE}: no class with a solve");
}
