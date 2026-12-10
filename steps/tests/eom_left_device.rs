//! The left sigma on a card (tier 4, `docs/eom_ccsd.md`, "The left
//! sigma", "The bars"): the frozen-core water of
//! `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), `σ = L A` at the
//! script's left probe pair (L1, L2) by the Λ phases' entries on their
//! homogeneous switch, σ1 and σ2 against the dense script's, 1e-10
//! relative.
//!
//! **The fixture** is `common::eom`'s: the script's B formed from the
//! tree's own AO B and the JSON's orbitals, and the run directory's
//! `mo_store` the store the dress phase reads. The dressed blocks and F̃
//! are the dress at the JSON's t1 and ε, t2 the JSON's; `(ia|jb)`, u, Φ
//! and the Fock blocks are formed on the host as the `ccsd` step forms
//! them, and h is the script's, `diag(ε) − G`. σ2 is the `ccsd_lambda`
//! step's g2 at L: the ladder phase over [`LambdaPhase::exchange`]'s copy
//! of `B̃_vv` with L2 in `t2`'s place, the homogeneous [`LambdaPhase`]'s
//! rows, summed by [`ResidualPhase::omega`]; σ1 its g1, the homogeneous
//! [`DensityPhase`]'s Λ1 shares over the ladder's part of Γ̃3 at L2.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`chain_device.rs`, `waters_b_matches_pyscf`), and
//! every term of `L A` is linear in L and a sum of products at most
//! bilinear in B̃, each linear in B, so it carries that error at first
//! order; its own rounding, sums of `n_aux`, `o v` and `v²` products, is
//! far under it. σ1 in full, on the 2-norm of the difference; σ2 on its
//! summary, as `common::eom::misses` reads it. The switch's own bars,
//! `g(L) − g(0)` and zero at `L = 0`, are `fb-cc`'s `tests/lambda_device.rs`'
//! and `tests/density_device.rs`'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

mod common;

use common::eom::{case, dims, dress, flat, h_mo, left_probes, misses, store, turn_blocks};
use fb_cc::ccsd::Vv;
use fb_cc::ccsd::density::DensityPhase;
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::LambdaPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream};

/// The bar, relative.
const BAR: f64 = 1e-10;

/// `values` on GPU 0, through `stream`, synced.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(0, values.len());
    let mut staged = budget.pinned::<f64>(0, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// `buf` on the host, synced.
fn download(budget: &Budget<'_>, stream: &Stream, buf: &DeviceBuf<f64>) -> Vec<f64> {
    let out = budget.pinned::<f64>(0, buf.len());
    stream.download(out, buf).unwrap().sync().unwrap().to_vec()
}

/// The dense script's frozen-core water: σ1 and σ2 at the left probe
/// pair against the JSON's `left` `sigma1` and `sigma2` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "one fixture's inputs, in order")]
fn the_left_sigma_matches_the_dense_scripts() {
    let _card = common::hold_the_card();
    let case = case();
    let (f, o, v, q) = dims(&case);
    let (n, len2) = (f + o + v, o * o * v * v);
    let store = store(&case, "eom_left");
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), len2);
    let (l1, l2) = left_probes(o, v);

    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // The dress at t1, F̃, the turn's host blocks and h.
    let dress_phase = DressPhase::new(q, (f, o, v), usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let at_t = dress(&dress_phase, (&budget, &held, &ring), store, &t1, None);
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((f, o, v, q), &t2, &at_t[2], &fock);
    let h = h_mo(&eps, f + o, q, store);

    let up = |x: &[f64]| upload(&budget, stream, x);
    let (d_t1, d_t2, d_u, d_g) = (up(&t1), up(&t2), up(&u), up(&g));
    let (d_l1, d_l2) = (up(&l1), up(&l2));
    let (d_oo, d_ov, d_vo) = (up(&at_t[0]), up(&at_t[2]), up(&at_t[1]));
    let (d_f_ov, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&fp_oo), up(&fp_vv));

    // The ladder's term over the exchanged copy, L2 in t2's place.
    let lambda = LambdaPhase::new(q, o, v, usize::MAX).unwrap().homogeneous();
    let mut exchanged = vec![f64::NAN; at_t[3].len()];
    lambda.exchange(&at_t[3], &mut exchanged);
    let ladder = {
        let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let mut dealt = phase.deal(1, &mut slices);
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let landing = budget.pinned::<f64>(0, phase.landing_len());
        let buffers = (phase.run_share(
            (0, 1),
            &held,
            &ring,
            staging,
            landing,
            Vv::Host(&exchanged),
            &d_l2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap();
        drop(buffers);
        drop(dealt);
        let mut ladder = vec![f64::NAN; len2];
        phase.gather(&slices, &mut ladder);
        ladder
    };

    // The homogeneous Λ phase's rows of Ŝ^Λ.
    let mut scratch = budget.device::<f64>(0, lambda.device_len());
    let mut out = budget.device::<f64>(0, lambda.out_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, lambda.staging_len());
    let staging = (lambda.run_share(
        (0, 1),
        &held,
        &ring,
        staging,
        &at_t[3],
        (&d_t2, &d_u),
        (&d_l1, &d_l2),
        (&d_g, &d_oo, &d_ov, &d_vo),
        (&d_f_ov, &d_fp_oo, &d_fp_vv),
        &mut scratch,
        &mut out,
    ))
    .unwrap();
    drop(staging);
    let rows = download(&budget, stream, &out);

    // The homogeneous density phase's g1: the ladder's part of Γ̃3 at L2,
    // then Λ1's shares.
    let density = DensityPhase::new(q, f, o, v, usize::MAX)
        .unwrap()
        .homogeneous();
    let mut scratch = budget.device::<f64>(0, density.device_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, density.staging_len());
    let landing = budget.pinned::<f64>(0, density.landing_len());
    let mut lad = vec![f64::NAN; q * v * v];
    let (staging, landing) = {
        let mut dealt = density.deal_ladder(1, &mut lad);
        (density.run_ladder_share(
            (0, 1),
            &held,
            &ring,
            staging,
            landing,
            &at_t[3],
            &d_t2,
            &d_l2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap()
    };
    let mut shares = vec![f64::NAN; density.batch_tasks() * o * v];
    {
        let mut dealt = density.deal_lambda(1, &mut shares);
        let ends = (density.run_lambda_share(
            (0, 1),
            &held,
            &ring,
            staging,
            landing,
            store,
            &lad,
            &h,
            &d_t1,
            &d_t2,
            &d_l1,
            &d_l2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap();
        drop(ends);
    }
    let mut g1 = vec![f64::NAN; o * v];
    density.gather_lambda(&shares, &mut g1);

    // σ = g at L: t̄^lad + Ŝ^Λ + P Ŝ^Λ, g1 beside it.
    let mut gathered = vec![f64::NAN; lambda.out_len()];
    lambda.gather(&[&rows[..]], &mut gathered);
    gathered[len2..].copy_from_slice(&g1);
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let mut sigma = vec![f64::NAN; residual.out_len()];
    residual.omega(&ladder, &gathered, &mut sigma);
    let (sigma2, sigma1) = sigma.split_at(len2);

    let left = &case["arrays"]["at_probes"]["left"];
    let want = flat(&left["sigma1"]["values"]);
    let diff: f64 = (sigma1.iter().zip(&want))
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss1 = (diff / norm).sqrt();
    let misses2 = misses(sigma2, &left["sigma2"]);
    println!(
        "σ1: {miss1:.1e} relative; σ2: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses2[0], misses2[1], misses2[2]
    );
    assert!(miss1 <= BAR, "σ1: {miss1:e}");
    let worst = misses2.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "σ2: {worst:e}");
}
