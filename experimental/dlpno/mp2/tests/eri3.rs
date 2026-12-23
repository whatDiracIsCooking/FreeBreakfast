//! The host three-index integrals (#5524) against PySCF's `int3c2e`, and
//! their blocks against the dense tensor.
//!
//! The bars:
//! - **The golden** at 1e-11 absolute: both sides are the same integrals,
//!   and what differs is rounding through the Boys function and the
//!   recursions, over elements of at most a few tens. `fb-integrals-host`'s
//!   metric test (`integrals/host/tests/host/metric.rs`) is the model: its
//!   bar is `1e-12 max |M_ref|` (`tests/common/mod.rs`, `BAR`), and this
//!   tensor's largest element is printed beside the error.
//! - **Symmetry in μ, ν** at 1e-13 absolute: `(μν|K)` and `(νμ|K)` are
//!   computed separately (no symmetry is used), by the same recursion with
//!   the two centres swapped.
//! - **Blocks** bitwise: a block and the tensor's slice are the same shell
//!   triples by the same code.
//! - **Timing** of the dense butane tensor, printed, never gated (run with
//!   `--ignored --nocapture` in release).

use std::time::Instant;

use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::molecules;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const GOLDEN_BAR: f64 = 1e-11;
const SYMMETRY_BAR: f64 = 1e-13;

fn eri3(name: &str) -> (Eri3, fb_basis::BasisSet) {
    let test = molecules::load(name).unwrap();
    let basis = test.basis().unwrap();
    let aux = test.aux_basis().unwrap();
    (Eri3::new(&basis, &aux), basis)
}

#[test]
fn water_matches_pyscf_int3c2e() {
    let (eri, _) = eri3("h2o");
    let (nao, naux) = (eri.nao(), eri.naux());
    assert_eq!((nao, naux), (24, 116));
    let golden = molecules::read_reference("eri3/h2o").unwrap();
    assert_eq!(golden.shape, [nao, nao, naux]);
    let got = eri.dense();
    assert_eq!(got.len(), golden.data.len());
    let (mut error, mut largest, mut at) = (0.0_f64, 0.0_f64, 0);
    for (i, (g, w)) in got.iter().zip(&golden.data).enumerate() {
        largest = largest.max(w.abs());
        if (g - w).abs() > error {
            error = (g - w).abs();
            at = i;
        }
    }
    println!(
        "h2o (μν|K): max |Δ| {error:.2e} at (μ {}, ν {}, K {}), max |ref| {largest:.3}, bar {GOLDEN_BAR:.0e}",
        at % nao,
        (at / nao) % nao,
        at / (nao * nao)
    );
    assert!(error <= GOLDEN_BAR, "max |Δ| {error:e}");

    let mut asymmetry = 0.0_f64;
    for k in 0..naux {
        for nu in 0..nao {
            for mu in 0..nao {
                let a = got[mu + nao * (nu + nao * k)];
                let b = got[nu + nao * (mu + nao * k)];
                asymmetry = asymmetry.max((a - b).abs());
            }
        }
    }
    println!("h2o (μν|K) - (νμ|K): max {asymmetry:.2e}, bar {SYMMETRY_BAR:.0e}");
    assert!(asymmetry <= SYMMETRY_BAR, "asymmetry {asymmetry:e}");
}

/// A seeded random sublist of `0..n`, shuffled, never empty.
fn sublist(rng: &mut XorShiftRng, n: usize) -> Vec<usize> {
    let mut list: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.4)).collect();
    if list.is_empty() {
        list.push(rng.random_range(0..n));
    }
    for i in (1..list.len()).rev() {
        list.swap(i, rng.random_range(0..=i));
    }
    list
}

#[test]
fn blocks_are_the_dense_tensors_slices_bitwise() {
    let (eri, basis) = eri3("h2o");
    let test = molecules::load("h2o").unwrap();
    let aux = test.aux_basis().unwrap();
    let dense = eri.dense();
    let (nao, nshell) = (eri.nao(), basis.nshells() as usize);
    let offset = |s: usize| basis.ao_offset_sphe(s as u32) as usize;
    let size = |s: usize| basis.shells()[s].function_count_sphe() as usize;
    let functions = |list: &[usize]| -> Vec<usize> {
        list.iter()
            .flat_map(|&s| offset(s)..offset(s) + size(s))
            .collect()
    };
    let mut rng = XorShiftRng::seed_from_u64(5524);
    for k in 0..aux.nshells() as usize {
        let (mu, nu) = (sublist(&mut rng, nshell), sublist(&mut rng, nshell));
        let block = eri.block(k, &mu, &nu);
        let (fmu, fnu) = (functions(&mu), functions(&nu));
        assert_eq!(
            (fmu.len(), fnu.len()),
            (eri.functions(&mu), eri.functions(&nu))
        );
        let k0 = aux.ao_offset_sphe(k as u32) as usize;
        let nk = aux.shells()[k].function_count_sphe() as usize;
        assert_eq!(block.len(), fmu.len() * fnu.len() * nk);
        for m in 0..nk {
            for (j, &nu_f) in fnu.iter().enumerate() {
                for (i, &mu_f) in fmu.iter().enumerate() {
                    let got = block[i + fmu.len() * (j + fnu.len() * m)];
                    let want = dense[mu_f + nao * (nu_f + nao * (k0 + m))];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "K shell {k} m {m}, μ {mu_f}, ν {nu_f}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "timing, reported not gated: run in release with --ignored --nocapture"]
fn butane_dense_tensor_timing() {
    let (eri, _) = eri3("butane");
    let start = Instant::now();
    let dense = eri.dense();
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "butane (μν|K), {} × {} × {}: {seconds:.2} s on {} rayon threads",
        eri.nao(),
        eri.nao(),
        eri.naux(),
        rayon::current_num_threads()
    );
    assert_eq!(dense.len(), eri.nao() * eri.nao() * eri.naux());
}
