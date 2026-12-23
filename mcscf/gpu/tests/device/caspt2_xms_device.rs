//! XMS's model space on GPU 0 (tier 4; `docs/caspt2.md`, "The multistate
//! forms", "The bars"), at every case of `caspt2_multistate.json`: the
//! skewed water SA-2 at equal and dynamic weights and with its O 1s
//! frozen, and the LiH SA-3 at equal and dynamic weights, from the
//! oracle's `(h, B)` and input roots.
//!
//! - **The Fock of the average**: D = Σ w_I γ^II from `caspt2::model_dm1`
//!   at the reference's weights, f by `caspt2::fock` against `fock_xms`
//!   within 1e-10, the DF contraction's rounding against the oracle's
//!   same-fit build. A dynamic case's weights are also
//!   `DynamicWeights::weights` at its CASSCF energies within 1e-9, the
//!   oracle's own `weights_vs_energies` gate: its weights settle to 1e-10
//!   a move, so the Fock reads the oracle's weights and keeps its 1e-10.
//! - **The model Fock and U**: F_IJ from the transition dm1 over f's
//!   canonical blocks against `model_fock`, its eigenvalues and U
//!   (`caspt2::rotation`) against `model_fock_eigenvalues` and
//!   `rotation`, each within 1e-10, U's sign and order the page's; and
//!   UᵀFU's off-diagonal within 1e-12, Jacobi's round-off on an F of norm
//!   ≈ 50 (ε ‖F‖ n ≈ 3e-14) with an order to spare.
//! - **The rotated roots** (`caspt2::rotate`): each one's dm1, by
//!   `model_dm1` over them, gives f by `caspt2::fock` against
//!   `fock_rms`, the Fock of that rotated state's own density (RMS's ω is
//!   the identity), and E0 = ⟨Ĩ|F̂|Ĩ⟩ over the average's f against XMS's
//!   `e0`, each within 1e-10, the same rounding as the average's.
//!
//! One run, the bars by that analysis (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::scratch_len;
use fb_ci::sigma::Layout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_mcscf::caspt2::{
    Space, average_dm1, canonicalize, canonicalize_scratch, fock, fock_host_len, fock_scratch,
    model_dm1, model_dm1_len, model_fock, rotate, rotation,
};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::integrals::Counts;

use crate::nevpt2_reference::npy;

/// Every multistate case of the oracle's.
const CASES: [&str; 5] = [
    "h2o_skew_631g_cas44_sa2",
    "h2o_skew_631g_cas44_sa2_dw",
    "h2o_skew_631g_cas44_sa2_fc",
    "lih_631g_cas22_sa3",
    "lih_631g_cas22_sa3_dw",
];
/// f, F_IJ, its eigenpairs, the rotated states' f and E0 against the
/// oracle.
const ORACLE: f64 = 1e-10;
/// UᵀFU's off-diagonal.
const DIAGONAL: f64 = 1e-12;
/// A dynamic case's weights against their function of the energies: the
/// oracle's own gate.
const WEIGHTS: f64 = 1e-9;

/// The multistate manifest.
fn manifest() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/caspt2/caspt2_multistate.json"
    );
    let text = std::fs::read_to_string(path).expect("the manifest");
    serde_json::from_str(&text).expect("the manifest")
}

/// A manifest array of numbers, nested lists flattened row by row.
fn numbers(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(numbers).collect(),
        x => vec![x.as_f64().expect("a number")],
    }
}

/// The largest |x − y| over two arrays.
fn largest(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// `data` uploaded into a device buffer.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// The device copy of `set` in `table` on GPU 0, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// f by `caspt2::fock` over the active density `gamma`, read back.
fn fock_of(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    space: &Space,
    (h, b): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    gamma: &[f64],
) -> (DeviceBuf<f64>, Vec<f64>) {
    let m = space.n_mo();
    let mut f = budget.device::<f64>(0, m * m);
    let mut scratch = budget.device::<f64>(0, fock_scratch(space, m));
    let host = budget.pinned::<f64>(0, fock_host_len(space));
    let up = fock(gpu, space, h, b, gamma, host, &mut f, &mut scratch).unwrap();
    drop(up.sync().unwrap());
    let back = read(budget, gpu.stream(), &f);
    (f, back)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn model_fock_rotation_and_rotated_dm1_match_the_oracle() {
    fb_core_gpu::check_library().unwrap();
    fb_ci::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    let manifest = manifest();
    for name in CASES {
        let c = &manifest["cases"][name];
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (n_core, frozen, a, n) = (size("ncore"), size("nfrozen"), size("nact"), size("nroots"));
        let space = Space {
            counts: Counts {
                aux: size("naux"),
                core: n_core - frozen,
                act: a,
                virt: size("nvirt"),
            },
            frozen,
        };
        let m = space.n_mo();
        let inputs = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
        let electrons = numbers(&c["nelecas"]);
        let (alpha, beta) = (
            StringSet::new(a, electrons[0] as usize).unwrap(),
            StringSet::new(a, electrons[1] as usize).unwrap(),
        );
        let (na, nb) = (alpha.count(), beta.count());
        let rows = na * nb;

        // The roots in the full layout, root r at `r rows`, from the npy's
        // (r, I_α, I_β) in Fortran order.
        let ci = npy(&inputs, "ci");
        assert_eq!(ci.len(), n * rows, "{name}: one vector a root");
        let vectors: Vec<f64> = (0..n * rows)
            .map(|k| {
                let (r, ia, ib) = (k / rows, (k % rows) / nb, k % nb);
                ci[r + n * (ia + na * ib)]
            })
            .collect();

        let mut tables = Scratch::new();
        let spans = (
            tables.span(DeviceStringSet::staging_len(&alpha)),
            tables.span(DeviceStringSet::staging_len(&beta)),
        );
        let held = Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        );
        held.budget("tables")
            .scratch(0, Kind::Device, tables.bytes());
        held.finish(&["tables"], &[vec![]]).unwrap();
        let lease = held.lease("tables");
        let dev_a = strings(&budget, on, lease.device(0, spans.0), &alpha);
        let dev_b = strings(&budget, on, lease.device(0, spans.1), &beta);
        let sets = (&dev_a, &dev_b);

        let roots = device(&budget, on, &vectors);
        let len = model_dm1_len(n, a);
        let mut dm1 = budget.device::<f64>(0, len);
        let mut work = budget.device::<f64>(0, scratch_len(a, rows));
        let host = budget.pinned::<f64>(0, len);
        let (pairs, host) = model_dm1(
            &gpu,
            sets,
            Layout::Full,
            (n, rows),
            &roots,
            &mut dm1,
            &mut work,
            host,
        )
        .unwrap();

        // The Fock of the average, at the reference's weights.
        let weights = numbers(&c["weights"]);
        if let Some(beta) = c["beta"].as_f64() {
            let energies = numbers(&c["casscf_energies"]);
            let dynamic = DynamicWeights::new(beta).unwrap().weights(&energies);
            let miss = largest(&dynamic, &weights);
            assert!(
                miss <= WEIGHTS,
                "{name}: the weights off DynamicWeights' by {miss:e}"
            );
        }
        let (h, b) = (
            device(&budget, on, &npy(&inputs, "h1")),
            device(&budget, on, &npy(&inputs, "b")),
        );
        let average = average_dm1(&pairs, &weights);
        let (f, got) = fock_of(&budget, &gpu, &space, (&h, &b), &average);
        let oracle = npy(&format!("caspt2/{name}"), "fock_xms");
        let fock_of_root =
            |of: &[f64], i: usize| -> Vec<f64> { (0..m * m).map(|pq| of[i + n * pq]).collect() };
        let miss = largest(&got, &fock_of_root(&oracle, 0));
        assert!(
            miss <= ORACLE,
            "{name}: the average's f off the oracle's by {miss:e}"
        );

        // Its canonical blocks, C the identity: the case's orbitals.
        let mut identity = vec![0.0; m * m];
        (0..m).for_each(|p| identity[p * (m + 1)] = 1.0);
        let mut cd = device(&budget, on, &identity);
        let (mut r, mut out) = (
            budget.device::<f64>(0, m * m),
            budget.device::<f64>(0, m * m),
        );
        let len = canonicalize_scratch(&space, m, |k| gpu.syevd_lwork(k)).unwrap();
        let mut scratch = budget.device::<f64>(0, len);
        let mut info = budget.device::<i32>(0, 2);
        let (canonical, _, _) = canonicalize(
            &gpu,
            &space,
            m,
            &f,
            &mut cd,
            &mut r,
            &mut out,
            &mut scratch,
            &mut info,
            budget.pinned::<f64>(0, m * a.max(1)),
            budget.pinned::<i32>(0, 2),
        )
        .unwrap();

        // F_IJ, its eigenpairs and UᵀFU.
        let model = model_fock(&canonical, &pairs, n);
        let miss = largest(&model, &numbers(&c["model_fock"]));
        assert!(miss <= ORACLE, "{name}: F_IJ off the oracle's by {miss:e}");
        let (values, u) = rotation(&model, n).unwrap();
        let miss = largest(&values, &numbers(&c["model_fock_eigenvalues"]));
        assert!(miss <= ORACLE, "{name}: F's eigenvalues off by {miss:e}");
        let miss = largest(&u, &numbers(&c["rotation"]));
        assert!(miss <= ORACLE, "{name}: U off the oracle's by {miss:e}");
        let off = (0..n * n)
            .filter(|ij| ij / n != ij % n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                let fu = |k: usize, l: usize| model[k * n + l] * u[l * n + j];
                (0..n)
                    .map(|k| u[k * n + i] * (0..n).map(|l| fu(k, l)).sum::<f64>())
                    .sum::<f64>()
            })
            .fold(0.0_f64, |x, y| x.max(y.abs()));
        assert!(off <= DIAGONAL, "{name}: UᵀFU off its diagonal by {off:e}");

        // The rotated roots, and each one's dm1.
        let mut u_dev = budget.device::<f64>(0, n * n);
        let mut rotated = budget.device::<f64>(0, n * rows);
        let up = rotate(
            &gpu,
            (n, rows),
            &u,
            budget.pinned::<f64>(0, n * n),
            &mut u_dev,
            &roots,
            &mut rotated,
        )
        .unwrap();
        drop(up.sync().unwrap());
        let (turned, _) = model_dm1(
            &gpu,
            sets,
            Layout::Full,
            (n, rows),
            &rotated,
            &mut dm1,
            &mut work,
            host,
        )
        .unwrap();
        let own = npy(&format!("caspt2/{name}"), "fock_rms");
        let e0 = numbers(&c["forms"]["xms"]["e0"]);
        for i in 0..n {
            let gamma = &turned[(i * n + i) * a * a..(i * n + i + 1) * a * a];
            let (_, got) = fock_of(&budget, &gpu, &space, (&h, &b), gamma);
            let miss = largest(&got, &fock_of_root(&own, i));
            assert!(
                miss <= ORACLE,
                "{name}: rotated state {i}'s f off by {miss:e}"
            );
            let miss = (canonical.e0(gamma) - e0[i]).abs();
            assert!(
                miss <= ORACLE,
                "{name}: rotated state {i}'s E0 off by {miss:e}"
            );
        }
    }
}
