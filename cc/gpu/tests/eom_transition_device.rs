//! EOM-CCSD's transition densities, `fb_cc::eom::transition`, on GPU 0
//! (tier 4), against their own traces over seeded amplitudes, λ, vectors
//! and integrals: the check that the reference's part is where the page
//! puts it and every other term traceless. The densities against the dense
//! script's are below.
//!
//! **The traces.** `𝒰` is a similarity, `(1 − t)ᵀ (1 + t)ᵀ = 1` with
//! `t² = 0`, and every F̄ is traceless (its bc and kj diagonals cancel, its
//! ai and kc blocks are off the diagonal), as is a commutator, so `tr
//! D^{k0} = 0` for any L and `tr D^{0k} = 2 n_occ (r0 + λ·R)` for any R
//! (`docs/eom_ccsd.md`, "The transition densities"). λ is scaled on the
//! host so that `r0 + λ·R = 0`, the biorthogonal pair's condition, and
//! both traces vanish. A frozen orbital carries no amplitude, so its row
//! and column of either density are zero but `D^{0k}`'s diagonal, `2 (r0
//! + λ·R)`, which the unscaled λ leaves nonzero.
//!
//! **The bar, 1e-12 of the density's 2-norm**: each trace is a sum of
//! `2 o² v²` (450) products of these magnitudes cancelling to zero,
//! `≈ 1e-14` of the norm at ε each, and the undressing's `n_mo`-term sums
//! add their own ε each; ten of that and margin. r0 against the host's
//! `η·R / ω`, two sums of at most `o² v²` products: 1e-13 relative.
//!
//! **Against the dense script**:
//! `fb_cc::eom::transition`'s densities on a card (tier 4,
//! `docs/eom_ccsd.md`, "The transition densities", "The bars"): the
//! frozen-core water of `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`),
//! its lowest root's R and L, the ground state's λ and t, `D^{0k}`,
//! `D^{k0}` and r0 against the dense script's, 1e-10 relative, and both
//! traces at the script's biorthogonal pair, 1e-12.
//!
//! **The fixture** is `common`'s: the script's B, the tree's fitted
//! tensor in the JSON's orbitals, as the committed MO store
//! (`tests/data/eom_mo_store_reference.py`), the store the dress phase reads. F̃ is the dress at the
//! JSON's t1 and ε, `(ia|jb)` formed on the host as the `ccsd` step forms
//! it (`common::turn_blocks`); t, λ, R, L and ω are the JSON's.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`fb-steps`' `chain_device.rs`, `waters_b_matches_pyscf`). Of the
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
//! sums are amplitude-sized. Their identities over any pair are the
//! `tests/eom_transition_device.rs`'.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]
mod common;

use common::{case, dims, dress, flat, store, turn_blocks, whole};
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::{OrbitalCounts, Vector};
use fb_cc::eom::transition::{Integrals, Results, Root, TransitionPhase};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{ForkStream, GpuResources, Part};
use fb_core_gpu::testing::{download, ledger, upload};

/// `n_frz`, `n_act`, `n_vir`: one frozen orbital, so its row is checked.
const DIMS: (usize, usize, usize) = (1, 3, 5);

/// The traces' bar, of the density's 2-norm.
const TRACE_BAR: f64 = 1e-12;

/// r0's bar, relative.
const R0_BAR: f64 = 1e-13;

/// `n` seeded numbers in [-1, 1) times `scale`.
fn seeded(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    Seeded::splitmix64(seed)
        .uniform(n)
        .into_iter()
        .map(|x| scale * x)
        .collect()
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(i: usize, j: usize, a: usize, b: usize) -> usize {
    let (_, o, v) = DIMS;
    b + v * (a + v * (j + o * i))
}

/// A seeded doubles tensor with `t_ij^ab = t_ji^ba`, of magnitude an
/// eighth.
fn symmetric(seed: u64) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let s = seeded(o * o * v * v, seed, 1.0);
    let mut t = vec![0.0; s.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t[at(i, j, a, b)] = 0.0625 * (s[at(i, j, a, b)] + s[at(j, i, b, a)]);
                }
            }
        }
    }
    t
}

/// `Σ x y`.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// The trace of the `n × n` row-major `d`, and its 2-norm.
fn trace_and_norm(d: &[f64], n: usize) -> (f64, f64) {
    let trace = (0..n).map(|p| d[p * (n + 1)]).sum();
    (trace, dot(d, d).sqrt())
}

/// Seeded t, λ, R, L, F̃_ov and `(ia|jb)` at ω = 0.4: λ scaled so `r0 +
/// λ·R = 0`, and unscaled, each pair's traces, r0 against the host's,
/// and the frozen orbital's row and column.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(clippy::too_many_lines, reason = "one fixture's inputs, in order")]
fn the_traces_are_the_reference_coefficients() {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let (f, o, v) = DIMS;
    let (n, nocc) = (f + o + v, f + o);
    let omega = 0.4;
    let t1 = seeded(o * v, 3, 0.1);
    let t2 = symmetric(5);
    let r1 = seeded(o * v, 7, 0.5);
    let r2 = symmetric(11);
    let l1 = seeded(o * v, 13, 0.5);
    let l2 = symmetric(17);
    let lam1 = seeded(o * v, 19, 0.1);
    let lam2 = symmetric(23);
    let f_ov = seeded(o * v, 29, 0.1);
    let g = symmetric(31);

    // r0 = η·R / ω on the host, and λ·R.
    let mut eta_r = 2.0 * dot(&f_ov, &r1);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let u = 2.0 * r2[at(i, j, a, b)] - r2[at(i, j, b, a)];
                    eta_r += g[at(i, j, a, b)] * u;
                }
            }
        }
    }
    let r0 = eta_r / omega;
    let lam_r = dot(&lam1, &r1) + dot(&lam2, &r2);
    // λ scaled so that r0 + λ·R = 0.
    let s = -r0 / lam_r;
    let scaled1: Vec<f64> = lam1.iter().map(|x| s * x).collect();
    let scaled2: Vec<f64> = lam2.iter().map(|x| s * x).collect();

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();
    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (d_t1, d_t2, d_r1, d_r2) = (up(&t1), up(&t2), up(&r1), up(&r2));
    let (d_l1, d_l2, d_f_ov, d_g) = (up(&l1), up(&l2), up(&f_ov), up(&g));

    let phase = TransitionPhase::new(f, o, v);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    let mut staging = Some(budget.pinned::<f64>(0, phase.staging_len()));
    let t = Vector {
        singles: whole(&d_t1),
        doubles: whole(&d_t2),
    };
    let root = Root {
        omega,
        t,
        l: t,
        r: Vector {
            singles: whole(&d_r1),
            doubles: whole(&d_r2),
        },
        integrals: Integrals {
            g: whole(&d_g),
            f_ov: whole(&d_f_ov),
        },
    };
    let mut d0k = |lam1: &[f64], lam2: &[f64]| {
        let (d_lam1, d_lam2) = (up(lam1), up(lam2));
        let mut d = budget.device::<f64>(0, n * n);
        let mut r0 = budget.device::<f64>(0, 1);
        stream.fill(&mut d, 0xFF).unwrap();
        staging = Some(
            (phase.d0k(
                &held,
                &ring,
                staging.take().unwrap(),
                &Root {
                    l: Vector {
                        singles: whole(&d_lam1),
                        doubles: whole(&d_lam2),
                    },
                    ..root
                },
                Results {
                    d: &mut d,
                    r0: &mut r0,
                },
                &mut scratch,
            ))
            .unwrap(),
        );
        (
            download(&budget, 0, stream, &d).unwrap(),
            download(&budget, 0, stream, &r0).unwrap()[0],
        )
    };
    let (biorthogonal, r0_biorthogonal) = d0k(&scaled1, &scaled2);
    let (unscaled, r0_unscaled) = d0k(&lam1, &lam2);
    drop(d0k);
    let mut d = budget.device::<f64>(0, n * n);
    stream.fill(&mut d, 0xFF).unwrap();
    (phase.dk0(
        &held,
        Vector {
            singles: whole(&d_t1),
            doubles: whole(&d_t2),
        },
        Vector {
            singles: whole(&d_l1),
            doubles: whole(&d_l2),
        },
        &mut d,
        &mut scratch,
    ))
    .unwrap();
    let dk0 = download(&budget, 0, stream, &d).unwrap();

    let miss_r0 = [r0_biorthogonal, r0_unscaled].map(|x| (x - r0).abs() / r0.abs());
    let (tr_0k, norm_0k) = trace_and_norm(&biorthogonal, n);
    let (tr_k0, norm_k0) = trace_and_norm(&dk0, n);
    let (tr_u, norm_u) = trace_and_norm(&unscaled, n);
    let want_u = 2.0 * nocc as f64 * (r0 + lam_r);
    println!(
        "r0 off by {:.1e} {:.1e} relative; tr D^0k {tr_0k:.1e} of {norm_0k:.3}, tr D^k0 \
         {tr_k0:.1e} of {norm_k0:.3}; unscaled λ: tr {tr_u:.6e} against {want_u:.6e}",
        miss_r0[0], miss_r0[1]
    );
    assert!(miss_r0.iter().all(|x| *x <= R0_BAR), "r0: {miss_r0:?}");
    assert!(tr_0k.abs() <= TRACE_BAR * norm_0k, "tr D^0k: {tr_0k:e}");
    assert!(tr_k0.abs() <= TRACE_BAR * norm_k0, "tr D^k0: {tr_k0:e}");
    assert!(
        (tr_u - want_u).abs() <= TRACE_BAR * norm_u,
        "tr D^0k at the unscaled λ: {tr_u:e} against {want_u:e}"
    );

    // The frozen orbital's row and column: zero, but D^0k's diagonal.
    let off_frozen = |d: &[f64]| {
        (0..n)
            .filter(|&q| q != 0)
            .fold(0.0_f64, |m, q| m.max(d[q].abs()).max(d[q * n].abs()))
    };
    assert_eq!(off_frozen(&unscaled), 0.0, "D^0k's frozen row and column");
    assert_eq!(off_frozen(&dk0), 0.0, "D^k0's frozen row and column");
    assert_eq!(dk0[0], 0.0, "D^k0's frozen diagonal");
    let diagonal = 2.0 * (r0 + lam_r);
    assert!(
        (unscaled[0] - diagonal).abs() <= TRACE_BAR * norm_u,
        "D^0k's frozen diagonal: {} against {diagonal}",
        unscaled[0]
    );
}

/// The bar against the script, relative.
const BAR: f64 = 1e-10;

/// The 2-norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|y| y * y).sum::<f64>().sqrt()
}

/// The relative 2-norm of `got − want`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    let diff: Vec<f64> = got.iter().zip(want).map(|(a, b)| a - b).collect();
    norm(&diff) / norm(want)
}

/// `D^{0k}` and r0 of `root`, then `D^{k0}` of the left vector `left` at
/// `root`'s amplitudes, each down from buffers of NaN bytes on `on`'s GPU
/// and ring stream, at `n` orbitals.
fn densities(
    phase: &TransitionPhase,
    budget: &Budget<'_>,
    held: &GpuResources,
    ring: &ForkStream,
    n: usize,
    root: &Root<'_>,
    left: Vector<Part<'_, f64>>,
) -> (Vec<f64>, f64, Vec<f64>) {
    let stream = held.stream();
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let (mut d, mut r0) = (budget.device::<f64>(0, n * n), budget.device::<f64>(0, 1));
    stream.fill(&mut d, 0xFF).unwrap();
    let to = Results {
        d: &mut d,
        r0: &mut r0,
    };
    let staging = (phase.d0k(held, ring, staging, root, to, &mut scratch)).unwrap();
    drop(staging);
    let (d0k, r0) = (
        download(budget, 0, stream, &d).unwrap(),
        download(budget, 0, stream, &r0).unwrap()[0],
    );
    stream.fill(&mut d, 0xFF).unwrap();
    (phase.dk0(held, root.t, left, &mut d, &mut scratch)).unwrap();
    let dk0 = download(budget, 0, stream, &d).unwrap();
    (d0k, r0, dk0)
}

/// The dense script's frozen-core water: `D^{0k}`, `D^{k0}` and r0 of its
/// lowest root against the JSON's at [`BAR`], and their traces at
/// [`TRACE_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transition_densities_match_the_dense_scripts() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let (n, nocc) = (f + o + v, f + o);
    let store = store();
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

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // F̃ at t1 and (ia|jb), as the `ccsd` step's turn has them.
    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let dress_phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let at_t = dress(&dress_phase, (&budget, &held, &ring), store, &t1, None);
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let (_, g, [f_ov, _, _]) = turn_blocks((f, o, v, q), &t2, &at_t[2], &fock);

    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (d_t1, d_t2, d_lam1, d_lam2) = (up(&t1), up(&t2), up(&lam1), up(&lam2));
    let (d_r1, d_r2, d_l1, d_l2) = (up(&r1), up(&r2), up(&l1), up(&l2));
    let (d_f_ov, d_g) = (up(&f_ov), up(&g));

    let t = Vector {
        singles: whole(&d_t1),
        doubles: whole(&d_t2),
    };
    let root_k = Root {
        omega,
        t,
        l: Vector {
            singles: whole(&d_lam1),
            doubles: whole(&d_lam2),
        },
        r: Vector {
            singles: whole(&d_r1),
            doubles: whole(&d_r2),
        },
        integrals: Integrals {
            g: whole(&d_g),
            f_ov: whole(&d_f_ov),
        },
    };
    let left = Vector {
        singles: whole(&d_l1),
        doubles: whole(&d_l2),
    };
    let phase = TransitionPhase::new(f, o, v);
    let (d0k, r0, dk0) = densities(&phase, &budget, &held, &ring, n, &root_k, left);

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
