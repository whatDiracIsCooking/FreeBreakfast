//! The `_into` forms against the `Vec` forms on GPU 0 (tier 4): at one
//! seeded random point, [`fixed_into`]'s rows and ⟨X, Y⟩, ⟨Y, Y⟩ are
//! [`fixed`]'s report, and [`reverse_into`]'s amplitudes, norm and energy
//! [`reverse`]'s, under an own and a transition seed, to the bit, for
//! every class but Sijrs. The rows start as NaN, so every perturber's is
//! written. The two forms are the one arithmetic in the one order: any
//! difference is a bug, not rounding.
//!
//! The case is the library's unit test, not one of `tests/device/`: the
//! two forms are the module's own, not the crate's API. Its point and bars
//! ([`Point`], [`with_bars`]) are `sc_hvp`'s rows test's too.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, part_mut};

use super::{EnergyBars, Seed, adjoint_scratch, fixed, fixed_into, reverse, reverse_into};
use crate::nevpt2::integrals::{Counts, MoBlocks};
use crate::nevpt2::sc::{Batch, Class, EnergyInputs, perturbers, walked};

/// A small point every class but Sijrs walks at.
pub(in crate::nevpt2) const COUNTS: Counts = Counts {
    aux: 5,
    core: 2,
    act: 2,
    virt: 3,
};
/// The point's seed.
const SEED: u64 = 4862;

/// `n` doubles from `seed` (splitmix64, uniform in [-1, 1)).
pub(in crate::nevpt2) fn uniform(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect()
}

/// `values` on GPU 0.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// Each double's bits.
pub(in crate::nevpt2) fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The lengths of `EnergyInputs`' ten device fields, in its order.
fn field_lens(c: &Counts) -> [usize; 10] {
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let n6 = n.pow(6);
    [
        n * n,
        n.pow(4),
        nv * n,
        n * nc,
        nv * nc,
        n * n,
        n.pow(4),
        n6,
        n6,
        n6,
    ]
}

/// The lengths of the five B blocks, `aa`, `ca`, `va`, `cv` and `vc`.
fn block_lens(c: &Counts) -> [usize; 5] {
    let (n, nc, nv, q) = (c.act, c.core, c.virt, c.aux);
    [n * n * q, nc * n * q, nv * n * q, nc * nv * q, nv * nc * q]
}

/// Zeroed bars and Λ, `run` handed them.
pub(in crate::nevpt2) fn with_bars<R>(
    budget: &Budget<'_>,
    stream: &Stream,
    run: impl FnOnce(&mut EnergyBars<'_>, &mut DeviceBuf<f64>) -> R,
) -> R {
    let c = &COUNTS;
    let lens = field_lens(c);
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let n_mo = c.core + c.act + c.virt;
    let mut lambda = upload(budget, stream, &vec![0.0; n_mo * n_mo * c.aux]);
    let (mut e_core, mut e_virt) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
        unreachable!()
    };
    let mut bars = EnergyBars {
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
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    run(&mut bars, &mut lambda)
}

/// A random point over [`COUNTS`] on GPU 0 from `seed`: its fields and
/// blocks, δ the identity, the core orbital energies below the virtual
/// ones.
pub(in crate::nevpt2) struct Point {
    fields: Vec<DeviceBuf<f64>>,
    delta: DeviceBuf<f64>,
    b: Vec<DeviceBuf<f64>>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl Point {
    pub(in crate::nevpt2) fn new(budget: &Budget<'_>, stream: &Stream, seed: u64) -> Point {
        let c = &COUNTS;
        let n = c.act;
        let fields = field_lens(c)
            .iter()
            .zip(0..)
            .map(|(&l, k)| upload(budget, stream, &uniform(seed + k, l)))
            .collect();
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let b = block_lens(c)
            .iter()
            .zip(20..)
            .map(|(&l, k)| upload(budget, stream, &uniform(seed + k, l)))
            .collect();
        Point {
            fields,
            delta: upload(budget, stream, &identity),
            b,
            e_core: uniform(seed + 30, c.core).iter().map(|x| x - 2.0).collect(),
            e_virt: uniform(seed + 31, c.virt).iter().map(|x| x + 2.0).collect(),
        }
    }

    pub(in crate::nevpt2) fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        let lens = block_lens(&COUNTS);
        let b = |k: usize| part(&self.b[k], 0, lens[k]);
        MoBlocks {
            aa: b(0),
            ca: b(1),
            va: b(2),
            cv: b(3),
            vc: b(4),
        }
    }

    pub(in crate::nevpt2) fn inputs(&self) -> EnergyInputs<'_> {
        let lens = field_lens(&COUNTS);
        let f = |k: usize| part(&self.fields[k], 0, lens[k]);
        EnergyInputs {
            h1e: f(0),
            h2e: f(1),
            h1e_v_sr: f(2),
            h1e_v_si: f(3),
            h1e_v_sir: f(4),
            dm1: f(5),
            dm2: f(6),
            dm3: f(7),
            f3ca: f(8),
            f3ac: f(9),
            delta: part(&self.delta, 0, COUNTS.act * COUNTS.act),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_into_forms_are_the_vec_forms_to_the_bit() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let c = &COUNTS;
    let point = Point::new(&budget, stream, SEED);
    let (blocks, inputs) = (point.blocks(), point.inputs());

    let classes = Class::ALL
        .into_iter()
        .filter(|&class| class != Class::Sijrs && walked(class, c));
    let mut checked = 0;
    for (class, k) in classes.zip(0_u64..) {
        let count = perturbers(class, c);
        assert!(count > 0, "{class:?} has perturbers at the point");
        let (dev, pinned) = adjoint_scratch(class, c, Batch::Budget).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let at = |j: u64| uniform(SEED + 100 * (k + 1) + j, count);
        let (p, q, r, a, bar) = (at(0), at(1), at(2), at(3), at(4));
        let seed = Seed::Fixed {
            p: &p,
            q: &q,
            r: &r,
            eta: (0.3, -0.2),
        };

        // The fixed walk's report.
        let report = with_bars(&budget, stream, |bars, lambda| {
            fixed(
                &gpu,
                class,
                c,
                &blocks,
                &inputs,
                Batch::Budget,
                seed,
                bars,
                (lambda, 0),
                &mut host,
                &mut work,
            )
            .unwrap()
        });
        let mut rows = [
            vec![f64::NAN; count],
            vec![f64::NAN; count],
            vec![f64::NAN; count],
        ];
        let eta = with_bars(&budget, stream, |bars, lambda| {
            let [norm, h, d] = &mut rows;
            fixed_into(
                &gpu,
                class,
                c,
                &blocks,
                (&inputs, [norm, h, d]),
                Batch::Budget,
                seed,
                bars,
                (lambda, 0),
                &mut host,
                &mut work,
            )
            .unwrap()
        });
        assert_eq!(bits(&rows[0]), bits(&report.norm), "{class:?}'s N");
        assert_eq!(bits(&rows[1]), bits(&report.h), "{class:?}'s H");
        assert_eq!(bits(&rows[2]), bits(&report.delta), "{class:?}'s Δ");
        assert_eq!(
            eta.map(|(x, y)| (x.to_bits(), y.to_bits())),
            report.eta.map(|(x, y)| (x.to_bits(), y.to_bits())),
            "{class:?}'s ⟨X, Y⟩ and ⟨Y, Y⟩"
        );

        // The own and the transition walk's amplitudes.
        for (what, seed) in [
            ("own", Seed::Own { weight: 0.7, a: &a }),
            ("transition", Seed::Transition(&bar)),
        ] {
            let whole = with_bars(&budget, stream, |bars, lambda| {
                reverse(
                    &gpu,
                    class,
                    c,
                    &blocks,
                    &inputs,
                    Batch::Budget,
                    seed,
                    bars,
                    (lambda, 0),
                    &mut host,
                    &mut work,
                )
                .unwrap()
            });
            let mut amplitudes = vec![f64::NAN; count];
            let into = with_bars(&budget, stream, |bars, lambda| {
                reverse_into(
                    &gpu,
                    class,
                    c,
                    &blocks,
                    (&inputs, &mut amplitudes),
                    Batch::Budget,
                    seed,
                    bars,
                    (lambda, 0),
                    &mut host,
                    &mut work,
                )
                .unwrap()
            });
            assert_eq!(
                bits(&amplitudes),
                bits(&whole.amplitudes),
                "{class:?}'s {what} amplitudes"
            );
            assert!(into.amplitudes.is_empty(), "{class:?}'s {what} energy");
            assert_eq!(
                (into.norm.to_bits(), into.energy.to_bits()),
                (whole.norm.to_bits(), whole.energy.to_bits()),
                "{class:?}'s {what} norm and energy"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 7, "every class but Sijrs is checked");
}
