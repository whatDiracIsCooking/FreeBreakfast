//! `fb_cc::eom::transition`'s densities on a card (tier 4,
//! `docs/eom_ccsd.md`, "The transition densities", "The bars"): the
//! frozen-core water of `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`),
//! its lowest root's R and L, the ground state's λ and t, `D^{0k}`,
//! `D^{k0}` and r0 against the dense script's, 1e-10 relative, and both
//! traces at the script's biorthogonal pair, 1e-12.
//!
//! **The fixture** is `common::eom`'s: the script's B formed from the
//! tree's own AO B and the JSON's orbitals, and the run directory's
//! `mo_store` the store the dress phase reads. F̃ is the dress at the
//! JSON's t1 and ε, `(ia|jb)` formed on the host as the `ccsd` step forms
//! it (`common::eom::turn_blocks`); t, λ, R, L and ω are the JSON's.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`chain_device.rs`, `waters_b_matches_pyscf`). Of the
//! inputs only r0 reads B, through F̃_ov and `(ia|jb)`, each linear or
//! bilinear in B, so it carries that error at first order; it is read
//! relative to its terms' Cauchy–Schwarz bound, `(2 ‖F̃_ov‖ ‖R1‖ + ‖(ia|jb)‖
//! ‖u(R)‖) / ω`, since this root's r0 is zero by symmetry. The densities
//! are linear in r0 beside sums of amplitude products, whose rounding is
//! far under the bar; each on the 2-norm of the difference.
//!
//! **The traces, 1e-12 of the density's 2-norm**: `tr D^{k0} = 0` for any
//! L and `tr D^{0k} = 2 n_occ (r0 + λ·R)`, zero at the script's pair, L
//! orthogonal to the reference and R its biorthogonal right vector; the
//! sums are amplitude-sized. Their identities over any pair are `fb-cc`'s
//! `tests/eom_transition_device.rs`'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

mod common;

use common::eom::{case, dims, dress, flat, store, turn_blocks};
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::eom::transition::TransitionPhase;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream};

/// The bar against the script, relative.
const BAR: f64 = 1e-10;

/// The traces' bar, of the density's 2-norm.
const TRACE_BAR: f64 = 1e-12;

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

/// The 2-norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|y| y * y).sum::<f64>().sqrt()
}

/// The relative 2-norm of `got − want`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    let diff: Vec<f64> = got.iter().zip(want).map(|(a, b)| a - b).collect();
    norm(&diff) / norm(want)
}

/// The dense script's frozen-core water: `D^{0k}`, `D^{k0}` and r0 of its
/// lowest root against the JSON's at [`BAR`], and their traces at
/// [`TRACE_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transition_densities_match_the_dense_scripts() {
    let _card = common::hold_the_card();
    let case = case();
    let (f, o, v, q) = dims(&case);
    let (n, nocc) = (f + o + v, f + o);
    let store = store(&case, "eom_transition");
    let arrays = &case["arrays"];
    let eps = flat(&arrays["eps"]["values"]);
    let t1 = flat(&arrays["t1"]["values"]);
    let t2 = flat(&arrays["t2"]);
    let (lam1, lam2) = (flat(&arrays["lambda1"]["values"]), flat(&arrays["lambda2"]));
    let root = &arrays["root"];
    let omega = root["omega"].as_f64().unwrap();
    let (r1, r2) = (flat(&root["r1"]), flat(&root["r2"]));
    let (l1, l2) = (flat(&root["l1"]), flat(&root["l2"]));
    let want_r0 = case["roots"][0]["r0"].as_f64().unwrap();
    assert_eq!(case["roots"][0]["omega"].as_f64().unwrap(), omega);
    assert!(t2.len() == o * o * v * v && r2.len() == t2.len() && l2.len() == t2.len());

    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // F̃ at t1 and (ia|jb), as the `ccsd` step's turn has them.
    let dress_phase = DressPhase::new(q, (f, o, v), usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let at_t = dress(&dress_phase, (&budget, &held, &ring), store, &t1, None);
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let (_, g, [f_ov, _, _]) = turn_blocks((f, o, v, q), &t2, &at_t[2], &fock);

    let up = |x: &[f64]| upload(&budget, stream, x);
    let (d_t1, d_t2, d_lam1, d_lam2) = (up(&t1), up(&t2), up(&lam1), up(&lam2));
    let (d_r1, d_r2, d_l1, d_l2) = (up(&r1), up(&r2), up(&l1), up(&l2));
    let (d_f_ov, d_g) = (up(&f_ov), up(&g));

    let phase = TransitionPhase::new(f, o, v);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let (mut d, mut r0) = (budget.device::<f64>(0, n * n), budget.device::<f64>(0, 1));
    stream.fill(&mut d, 0xFF).unwrap();
    let staging = (phase.d0k(
        &held,
        &ring,
        staging,
        omega,
        (&d_t1, &d_t2),
        (&d_lam1, &d_lam2),
        (&d_r1, &d_r2),
        (&d_f_ov, &d_g),
        &mut d,
        &mut r0,
        &mut scratch,
    ))
    .unwrap();
    drop(staging);
    let (d0k, r0) = (
        download(&budget, stream, &d),
        download(&budget, stream, &r0)[0],
    );
    stream.fill(&mut d, 0xFF).unwrap();
    (phase.dk0(&held, (&d_t1, &d_t2), (&d_l1, &d_l2), &mut d, &mut scratch)).unwrap();
    let dk0 = download(&budget, stream, &d);

    // r0's scale: its two terms' Cauchy–Schwarz bound.
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let mut u = vec![0.0; r2.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    u[at(i, j, a, b)] = 2.0 * r2[at(i, j, a, b)] - r2[at(i, j, b, a)];
                }
            }
        }
    }
    let scale = (2.0 * norm(&f_ov) * norm(&r1) + norm(&g) * norm(&u)) / omega;
    let miss_r0 = (r0 - want_r0).abs() / scale;
    let miss_0k = relative(&d0k, &flat(&root["d0k"]["values"]));
    let miss_k0 = relative(&dk0, &flat(&root["dk0"]["values"]));
    let trace = |d: &[f64]| (0..n).map(|p| d[p * (n + 1)]).sum::<f64>();
    let (tr_0k, tr_k0) = (trace(&d0k), trace(&dk0));
    println!(
        "r0 {r0:.3e} against {want_r0:.3e}, off by {miss_r0:.1e} of {scale:.3}; D^0k, D^k0 off \
         by {miss_0k:.1e} {miss_k0:.1e} relative; tr D^0k {tr_0k:.1e} of {:.3}, tr D^k0 \
         {tr_k0:.1e} of {:.3} ({nocc} occupied)",
        norm(&d0k),
        norm(&dk0)
    );
    assert!(miss_r0 <= BAR, "r0: {miss_r0:e}");
    assert!(miss_0k <= BAR, "D^0k: {miss_0k:e}");
    assert!(miss_k0 <= BAR, "D^k0: {miss_k0:e}");
    assert!(tr_0k.abs() <= TRACE_BAR * norm(&d0k), "tr D^0k: {tr_0k:e}");
    assert!(tr_k0.abs() <= TRACE_BAR * norm(&dk0), "tr D^k0: {tr_k0:e}");
}
