//! `fb_mcscf::cubic::rotation::sums` (`docs/casscf_cubic.md`, "Root
//! rotations", "The bars") against the CASSCF cubic's harness
//! (`casscf_cubic.json`, `tools/emit/casscf_cubic_prototype.py`) at its
//! two equal-weight cases, (0.5, 0.5) root 1 and (0.4, 0.4, 0.2) root 0,
//! pair (0, 1): at the harness's `block_h_x` and `phi_x`, eq. elim's
//! `elim_block` and `elim_diagonal` each within twice its error bar. The
//! device's ℍ^x and φ^x are held to those arrays by
//! `cubic_response_device::the_block_b_and_zx_match_the_harness_at_equal_weights`.
//! No device: it reads files.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use std::path::{Path, PathBuf};

use fb_mcscf::cubic::rotation::sums;
use serde_json::Value;

fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data(file)).expect("the array").data
}

fn index(v: &Value) -> usize {
    v.as_u64().expect("an index") as usize
}

#[test]
fn the_block_and_diagonal_sums_are_the_harnesss() {
    let text = std::fs::read_to_string(data("casscf_cubic.json")).expect("the harness");
    let harness: Value = serde_json::from_str(&text).unwrap();
    for name in ["h2o_631g_sa2", "h2o_631g_sa3_mixed"] {
        let case = (harness["cases"].as_array().expect("cases").iter())
            .find(|c| c["name"] == name)
            .expect("the case");
        let weights: Vec<f64> = (case["weights"].as_array().expect("weights").iter())
            .map(|w| w.as_f64().expect("a weight"))
            .collect();
        let (r, root, n) = (weights.len(), index(&case["root"]), index(&case["n"]));
        let block: Vec<usize> = case["block"]
            .as_array()
            .expect("the block")
            .iter()
            .map(index)
            .collect();
        let others: Vec<usize> = block.iter().copied().filter(|&s| s != root).collect();
        let array = |key: &str| {
            let entry = &case["arrays"][key];
            let bar = 2.0 * entry["error_bar"].as_f64().expect(key);
            (read(entry["file"].as_str().expect(key)), bar)
        };

        // The harness's [s][s′][x] and [s][x], Fortran order, into the
        // block's layouts over every root.
        let (hx, _) = array("block_h_x");
        let (angles, _) = array("phi_x");
        let (m, k) = (block.len(), others.len());
        let mut coupling = vec![0.0; r * r * n];
        let mut phi = vec![0.0; r * r * n];
        for x in 0..n {
            for (j, &t) in block.iter().enumerate() {
                for (i, &s) in block.iter().enumerate() {
                    coupling[s + r * (t + r * x)] = hx[i + m * (j + m * x)];
                }
            }
            for (i, &s) in others.iter().enumerate() {
                phi[s + r * (root + r * x)] = angles[i + k * x];
            }
        }
        let (mut got_block, mut got_diagonal) = (vec![0.0; n * n * n], vec![0.0; n * n * n]);
        sums(
            &weights,
            root,
            (&coupling, &phi),
            (&mut got_block, &mut got_diagonal),
        );
        for (key, got) in [("elim_block", &got_block), ("elim_diagonal", &got_diagonal)] {
            let (want, bar) = array(key);
            let mut off = 0.0_f64;
            for x in 0..n {
                for y in 0..n {
                    for z in 0..n {
                        let w = want[x + n * (y + n * z)];
                        off = off.max((got[(x * n + y) * n + z] - w).abs());
                    }
                }
            }
            let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            println!("{name} {key}: off {off:.3e} of {largest:.3e}, bar {bar:.3e}");
            assert!(off <= bar, "{name} {key}: off {off:.3e} past {bar:.3e}");
        }
    }
}
