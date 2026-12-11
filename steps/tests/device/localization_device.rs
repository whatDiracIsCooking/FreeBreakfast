//! The localization step on a card (tier 4): water's DF-RHF in cc-pVDZ
//! over cc-pVDZ-JKFIT, its occupied orbitals localized at both exponents
//! over Mulliken populations and at Knizia's over the IAOs (`mode =
//! "ibo"`), under the NaN fill and the allocation record, written and
//! read back.
//! The sweep body against PySCF's maximum is the fixture case in
//! `src/steps/scf/localization.rs`; this is the step on the chain: its order,
//! its products, and that what it wrote is orthonormal localized orbitals.
//!
//! **The bars, by analysis, one run.**
//!
//! - `localized_orbitals.npy` is the host copy's bits: no arithmetic between them.
//! - **The order.** On the host, from the written C and the orbital
//!   energies of `orbital_energies.npy`, `F = S C diag(ε) Cᵀ S` (C diagonalizes the
//!   Fock matrix its last Roothaan step solved), with S the host's
//!   overlap, and `f_i = c_iᵀ F c_i` for each written column. The step's
//!   key is `Σ_k ε_k U_ki²`, the same number by another association, each
//!   off by round-off in sums of a few dozen terms of at most `max|ε|`
//!   (about 20 Eh for water's O 1s) and by `Cᵀ S C - I`, of order 1e-14:
//!   1e-12 Eh. Each `f_i` is at least `f_{i-1} - 1e-10` Eh, a margin of
//!   two decades, so a near-tie may swap within it and nothing else.
//! - `C_localᵀ S C_local = I` to 1e-10, which catches a column copied
//!   twice or left unwritten (NaN under the fill): the SCF's commutator
//!   tolerance of 1e-7 bounds nothing here, since the rotation is exact
//!   within the occupied space, and S's host and device builds agree to
//!   1e-12 of the largest element.
//! - L after is at least L before, and the run took a sweep.
//! - Under `livvo = true` (over Mulliken populations, so MINAO is placed
//!   for the LIVVOs alone): `LᵀSL = I` and `C_occᵀ S L = 0` to 1e-10, the
//!   IAOs' rounding two decades under, and the LIVVOs' `⟨l|F|l⟩`
//!   ascending, `localization.json`'s `livvo` object the `Output`'s, and
//!   `localization_livvo.molden` written. The canonical virtuals' `t_val`
//!   each in `[0, 1]` to 1e-12 and summing to `v` to 1e-10, the products'
//!   rounding over 19 sums of squares; each LIVVO's populations summing
//!   to one to 1e-10, `LᵀSL = I`'s bar; and water's two LIVVOs read as σ*
//!   on O and one H each, a different H each, the C++ step's check. Their
//!   numbers against PySCF are the fixture case's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's paths and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{LocalizationStep, ScfStep, run};
use serde_json::Value;

/// `a b`, `a` `r × k` and `b` `k × c`, column-major.
fn mul(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for l in 0..k {
            let blj = b[l + k * j];
            for i in 0..r {
                out[i + r * j] += a[i + r * l] * blj;
            }
        }
    }
    out
}

/// `aᵀ`, `a` `r × c`.
fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for i in 0..r {
            out[j + c * i] = a[i + r * j];
        }
    }
    out
}

/// Water localized at `exponent` in `mode`, with the LIVVOs where
/// `livvo`, written into a directory of its own, and its products checked
/// against the module's bars.
fn water_at(exponent: i32, mode: &str, livvo: bool) {
    // FULL CHAIN: the family's representative, the localization on the
    // chain from the SAD guess.
    let mut config = common::chain("h2o.xyz");
    let exponent_key = format!("exponent = {exponent}\nmode = \"{mode}\"\nlivvo = {livvo}");
    config.set_table("scf.localization", &exponent_key).unwrap();
    config.resources.nan_fill = true;
    let dir = common::fresh_output(&format!("localization_device_{mode}_{exponent}_{livvo}"));
    config.output = Some(dir.clone());
    let run = run(config, Backing::Real).expect("the chain runs");
    run.write().unwrap();

    let shared = run.plan.bus().shared();
    let (n, m) = (shared.dims.n_ao, shared.dims.n_beta);
    let local = run.plan.output(LocalizationStep);
    let array = fb_io::npy::read_npy(&dir.join("localized_orbitals.npy")).unwrap();
    assert_eq!(array.shape, [n, m]);
    assert!(
        array
            .data
            .iter()
            .zip(local.c())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "localized_orbitals.npy is not the host copy"
    );
    let c_local = array.data;
    let c = fb_io::npy::read_npy(&dir.join("orbitals.npy"))
        .unwrap()
        .data;
    let epsilon = fb_io::npy::read_npy(&dir.join("orbital_energies.npy"))
        .unwrap()
        .data;
    let s = common::unpack(&fb_integrals_host::s_overlap::overlap(&shared.basis), n);

    // F = (S C) diag(ε) (S C)ᵀ, then f_i = c_iᵀ F c_i.
    let sc = mul(&s, &c, n, n, n);
    let mut sc_eps = sc.clone();
    for (j, e) in epsilon.iter().enumerate() {
        sc_eps[n * j..n * (j + 1)].iter_mut().for_each(|v| *v *= e);
    }
    let f = mul(&sc_eps, &transpose(&sc, n, n), n, n, n);
    let fc = mul(&f, &c_local, n, n, m);
    let key: Vec<f64> = (0..m)
        .map(|i| (0..n).map(|r| c_local[r + n * i] * fc[r + n * i]).sum())
        .collect();
    println!("water p={exponent}: <i|F|i> = {key:.6?}");
    for i in 1..m {
        assert!(
            key[i] >= key[i - 1] - 1e-10,
            "p={exponent}: column {i}'s <F> {} below column {}'s {}",
            key[i],
            i - 1,
            key[i - 1]
        );
    }

    let gram = mul(
        &transpose(&c_local, n, m),
        &mul(&s, &c_local, n, n, m),
        m,
        n,
        m,
    );
    let off = (0..m * m)
        .map(|k| (gram[k] - f64::from(u8::from(k % (m + 1) == 0))).abs())
        .fold(0.0_f64, |a, b| if b.is_nan() { b } else { a.max(b) });
    assert!(
        off <= 1e-10,
        "p={exponent}: |C_localᵀ S C_local - I| = {off:e}"
    );

    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("localization.json")).unwrap())
            .unwrap();
    let (before, after) = (
        json["functional_before"].as_f64().unwrap(),
        json["functional_after"].as_f64().unwrap(),
    );
    assert_eq!(before.to_bits(), local.functional_before().to_bits());
    assert_eq!(after.to_bits(), local.functional_after().to_bits());
    assert_eq!(json["sweeps"], local.sweeps());
    assert_eq!(json["exponent"], exponent);
    assert_eq!(json["mode"], mode);
    assert!(
        after >= before && local.sweeps() >= 1,
        "p={exponent}: L {before} -> {after} in {} sweeps",
        local.sweeps()
    );
    assert!(run.plan.output(ScfStep).converged());
    if livvo {
        let extras = local.livvo().expect("the LIVVOs");
        let livvo = extras.orbitals();
        let (l, v) = (livvo.c(), livvo.n_cols());
        let gram = mul(&transpose(l, n, v), &mul(&s, l, n, n, v), v, n, v);
        let overlap = mul(&transpose(&c[..n * m], n, m), &mul(&s, l, n, n, v), m, n, v);
        let off = (0..v * v)
            .map(|k| (gram[k] - f64::from(u8::from(k.is_multiple_of(v + 1)))).abs())
            .chain(overlap.iter().map(|x| x.abs()))
            .fold(0.0_f64, |a, b| if b.is_nan() { b } else { a.max(b) });
        assert!(off <= 1e-10, "|LᵀSL - I|, |C_occᵀ S L| = {off:e}");
        let energies = livvo.orbital_energies();
        assert!(
            energies.windows(2).all(|w| w[1] >= w[0]),
            "the LIVVOs' <l|F|l> {energies:?}"
        );
        assert_eq!(json["livvo"]["sweeps"], livvo.sweeps());
        let after = json["livvo"]["functional_after"].as_f64().unwrap();
        assert_eq!(after.to_bits(), livvo.functional_after().to_bits());
        assert!(dir.join("localization_livvo.molden").is_file());
        livvo_extras(&json["livvo"], extras, (n - m, v, shared.dims.n_atom));
        println!("water: {v} LIVVOs, <l|F|l> {energies:.6?}, |LᵀSL - I|, |C_occᵀ S L| {off:.1e}");
    }
    println!(
        "water p={exponent}: L {before:.12} -> {after:.12} in {} sweeps, |C_localᵀ S C_local - I| {off:.1e}",
        local.sweeps()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Water's valence characters and LIVVO bonds, in the record as in the
/// `Output` (`r` virtuals, `v` LIVVOs, `n_atom` atoms): the module's bars.
fn livvo_extras(json: &Value, livvo: &fb_steps::Livvo, (r, v, n_atom): (usize, usize, usize)) {
    let t_val = livvo.valence_character();
    let written: Vec<f64> = (json["valence_character"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!(
        t_val.len() == r
            && written
                .iter()
                .zip(t_val)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the record's valence characters are not the Output's"
    );
    let sum: f64 = t_val.iter().sum();
    assert!(
        t_val.iter().all(|t| (-1e-12..=1.0 + 1e-12).contains(t)) && (sum - v as f64).abs() <= 1e-10,
        "t_val {t_val:?} not in [0, 1] or not summing to {v}"
    );
    let populations = livvo.populations();
    for (j, q) in populations.chunks(4 * n_atom).enumerate() {
        let total: f64 = q.iter().sum();
        assert!(
            (total - 1.0).abs() <= 1e-10,
            "LIVVO {j}'s populations sum to {total}"
        );
    }
    // Each LIVVO a σ* on O (atom 0) and one H, a different H each.
    let bonds = json["bonds"].as_array().unwrap();
    assert_eq!(bonds.len(), v, "the bonds");
    let mut on_hydrogen = vec![false; n_atom];
    for bond in bonds {
        let atoms: Vec<u64> = (bond["centers"].as_array().unwrap().iter())
            .map(|c| c["atom"].as_u64().unwrap())
            .collect();
        assert!(
            bond["kind"] == "sigma" && atoms.len() == 2 && atoms.contains(&0),
            "a LIVVO not σ* on O and one H: {bond}"
        );
        let h = atoms.iter().copied().max().unwrap() as usize;
        assert!(!on_hydrogen[h], "two LIVVOs on atom {h}");
        on_hydrogen[h] = true;
    }
    println!(
        "water: t_val {t_val:.4?} summing to {sum:.12}, bonds {}",
        json["bonds"]
    );
}

/// Water at `L_2` and `L_4` over Mulliken populations, the first with its
/// LIVVOs, and at `L_4` over the IAOs: the family's representative, the
/// chain once per run. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_localized_orbitals_are_written_in_fock_order() {
    water_at(2, "pipek_mezey", true);
    water_at(4, "pipek_mezey", false);
    water_at(4, "ibo", false);
}
