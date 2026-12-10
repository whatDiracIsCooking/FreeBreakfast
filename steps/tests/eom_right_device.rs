//! `fb_cc::eom::right`'s right phase on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), the right sigma's
//! every term but the ladder's at the script's probe pair (R1, R2), σ1
//! and the non-ladder σ2, `P Ŝˣ`, against the dense script's, 1e-10
//! relative.
//!
//! **The fixture** is `common::eom`'s: the script's B formed from the
//! tree's own AO B and the JSON's orbitals, and the run directory's
//! `mo_store` the store the dress phase reads. The dressed blocks and F̃
//! are the dress at the JSON's t1 and ε, the first-order blocks and F̃ˣ
//! the first-order dress along the probe's R1, t2 the JSON's; `(ia|jb)`,
//! u, Φ and the Fock blocks are formed on the host as the `ccsd` step
//! forms them, Φᴿ by the phase on the card, and σ summed on the card by
//! [`RightPhase::sum`] over a zero ladder.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`chain_device.rs`, `waters_b_matches_pyscf`), and
//! every term is a sum of products at most bilinear in B̃ and B̃ˣ, each
//! linear in B, through F̃ and F̃ˣ too, so it carries that error at first
//! order; its own rounding, sums of `n_aux`, `o v` and `v²` products, is
//! far under it. σ1 in full, on the 2-norm of the difference; `P Ŝˣ` on
//! its summary, as `common::eom::misses` reads it. The phase's own bars,
//! against the residual phase at scaled amplitudes and slabs and across
//! placements, are `fb-cc`'s `tests/eom_right_device.rs`'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

mod common;

use common::eom::{case, dims, dress, flat, misses, probes, store};
use fb_cc::ccsd::Vv;
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::eom::right::RightPhase;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part_mut};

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

/// The dense script's frozen-core water: σ1 and `P Ŝˣ` against the
/// JSON's `sigma1` and `rest` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "one fixture's inputs, in order")]
fn the_right_phase_matches_the_dense_scripts() {
    let _card = common::hold_the_card();
    let case = case();
    let (f, o, v, q) = dims(&case);
    let (n, nocc) = (f + o + v, f + o);
    let store = store(&case, "eom_right");
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), o * o * v * v);
    let (r1, r2) = probes(o, v);

    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // The dress at t1 and the first-order dress along R1; F̃ and F̃ˣ.
    let dress_phase = DressPhase::new(q, (f, o, v), usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let on = (&budget, &*held, &ring);
    let at_t = dress(&dress_phase, on, store, &t1, None);
    let along = dress(&dress_phase, on, store, &t1, Some(&r1));
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let mut fock_x = vec![f64::NAN; n * n];
    dress_phase.first_order_fock(&fock, &r1, &along[4], &mut fock_x);

    // u, (ia|jb) and Φ on the host, as the `ccsd` step's turn has them.
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let ov = &at_t[2];
    let (mut u, mut g) = (vec![0.0; t2.len()], vec![0.0; t2.len()]);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    u[at(i, j, a, b)] = 2.0 * t2[at(i, j, a, b)] - t2[at(i, j, b, a)];
                    g[at(i, j, a, b)] = (0..q)
                        .map(|p| ov[p + q * (a + v * i)] * ov[p + q * (b + v * j)])
                        .sum();
                }
            }
        }
    }
    let mut phi_vv = vec![0.0; v * v];
    let mut phi_oo = vec![0.0; o * o];
    for k in 0..o {
        for l in 0..o {
            for c in 0..v {
                for d in 0..v {
                    for b in 0..v {
                        phi_vv[c + v * b] += u[at(k, l, b, d)] * g[at(k, l, c, d)];
                    }
                    for j in 0..o {
                        phi_oo[j + o * k] += u[at(l, j, c, d)] * g[at(k, l, d, c)];
                    }
                }
            }
        }
    }
    // A Fock matrix's blocks over the active orbitals: ov (o × v), vo
    // (v × o), oo ([k, j]) plus `oo_add`, vv ([b, c]) less `vv_less`.
    let blocks = |fk: &[f64], oo_add: &[f64], vv_less: &[f64]| {
        let (mut f_ov, mut f_vo) = (vec![0.0; o * v], vec![0.0; v * o]);
        let (mut f_oo, mut f_vv) = (vec![0.0; o * o], vec![0.0; v * v]);
        for k in 0..o {
            for c in 0..v {
                f_ov[c + v * k] = fk[(f + k) * n + nocc + c];
                f_vo[k + o * c] = fk[(nocc + c) * n + f + k];
            }
            for j in 0..o {
                f_oo[j + o * k] = fk[(f + k) * n + f + j] + oo_add[j + o * k];
            }
        }
        for b in 0..v {
            for c in 0..v {
                f_vv[c + v * b] = fk[(nocc + b) * n + nocc + c] - vv_less[c + v * b];
            }
        }
        [f_ov, f_vo, f_oo, f_vv]
    };
    let [f_ov, _, fp_oo, fp_vv] = blocks(&fock, &phi_oo, &phi_vv);

    let up = |x: &[f64]| upload(&budget, stream, x);
    let (d_t2, d_u, d_r2, d_g) = (up(&t2), up(&u), up(&r2), up(&g));
    let (d_oo, d_ov, d_vo) = (up(&at_t[0]), up(&at_t[2]), up(&at_t[1]));
    let (d_oox, d_vox) = (up(&along[0]), up(&along[1]));
    let (d_f_ov, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&fp_oo), up(&fp_vv));

    // Φᴿ on the card, then F′ˣ = F̃ˣ ∓ Φᴿ.
    let phase = RightPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(phase.width() == o && phase.vir_width() == v);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let (mut d_phi_vv, mut d_phi_oo) = (
        budget.device::<f64>(0, v * v),
        budget.device::<f64>(0, o * o),
    );
    (phase.phi(
        &held,
        &d_g,
        &d_r2,
        &mut d_phi_vv,
        &mut d_phi_oo,
        &mut scratch,
    ))
    .unwrap();
    let (phi_r_vv, phi_r_oo) = (
        download(&budget, stream, &d_phi_vv),
        download(&budget, stream, &d_phi_oo),
    );
    let [fx_ov, fx_vo, fpx_oo, fpx_vv] = blocks(&fock_x, &phi_r_oo, &phi_r_vv);
    let (d_fx_ov, d_fx_vo, d_fpx_oo, d_fpx_vv) = (up(&fx_ov), up(&fx_vo), up(&fpx_oo), up(&fpx_vv));

    // The phase in one share, then σ on the card over a zero ladder.
    let mut out = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut out, 0xFF).unwrap();
    stream.fill(&mut scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let staging = (phase.run_share(
        (0, 1),
        &held,
        &ring,
        staging,
        [Vv::Host(&at_t[3]), Vv::Host(&along[3])],
        (&d_t2, &d_u, &d_r2),
        (&d_g, &d_oo, &d_ov, &d_vo),
        (&d_oox, &d_vox),
        (&d_f_ov, &d_fp_oo, &d_fp_vv),
        (&d_fx_ov, &d_fx_vo, &d_fpx_oo, &d_fpx_vv),
        &mut scratch,
        &mut out,
    ))
    .unwrap();
    drop(staging);
    let mut sigma = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut sigma, 0xFF).unwrap();
    stream.zero(&mut part_mut(&mut sigma, 0, t2.len())).unwrap();
    phase.sum(&held, &out, &mut sigma).unwrap();
    let sigma = download(&budget, stream, &sigma);
    let (rest, sigma1) = sigma.split_at(t2.len());

    let right = &case["arrays"]["at_probes"]["right"];
    let want = flat(&right["sigma1"]["values"]);
    let diff: f64 = (sigma1.iter().zip(&want))
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss1 = (diff / norm).sqrt();
    let misses2 = misses(rest, &right["rest"]);
    println!(
        "σ1: {miss1:.1e} relative; P Ŝˣ: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses2[0], misses2[1], misses2[2]
    );
    assert!(miss1 <= BAR, "σ1: {miss1:e}");
    let worst = misses2.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "P Ŝˣ: {worst:e}");
}
