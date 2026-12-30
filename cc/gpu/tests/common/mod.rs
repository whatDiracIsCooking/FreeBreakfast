//! What fb-cc's EOM-CCSD phase tests share (`docs/eom_ccsd.md`, "The
//! bars"): the frozen-core water of `tests/data/eom_ccsd_terms.json`
//! (`eom_ccsd_dense.py`), its arrays, the script's probe vectors, the
//! committed MO store at the JSON's orbitals (`eom_mo_store_reference.py`,
//! the tree's fitted tensor over the dense script's orbitals, guarded by
//! `fb-steps`' `tests/eom_mo_store_device.rs`), the dress phase's ends at
//! the JSON's t1 and along a singles vector, the script's h in its
//! orbitals, the amplitudes' turn's host blocks, and an array's misses
//! against the JSON's summary of it. And the CCSD iteration's
//! (`tests/ccsd_device.rs`): a case of `ccsd.json` and its
//! committed MO store, orbital energies and E_scf (`ccsd_store`, the same
//! generator's rows), and `ccsd`, the iteration over one; the Λ
//! iteration's (`tests/lambda_device.rs`): `ccsd_core`, a row's
//! core Hamiltonian and orbitals, `lambda`, the iteration over them, and a
//! case of `ccsd_gradient.json`; the densities': a row's nuclear
//! repulsion; the EOM-CCSD solve's (`tests/eom_device.rs`): a
//! case of `eom_ccsd.json`; and the CCSD Hessian's pieces': a row's
//! first-order harness (`harness`, `ccsd_hessian_harness_reference.py`).

#![expect(
    dead_code,
    reason = "each test binary uses its own part of the fixture"
)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fb_cc::ccsd::dress::{DressPhase, Dressed, Ends, Undressed};
use fb_cc::ccsd::iteration::{self, Context, Converged, Cut, Work, carve, carve_gpu0, tenants};
use fb_cc::ccsd::{Carved, Gpus, Share, Vector, lambda};
use fb_core::error_handling::Result;
use fb_core::primitives::{lower_index, max_abs, triangle_len};
use fb_core_gpu::budget::{Budget, Kind};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part};
use fb_core_gpu::testing::{ledger, upload};
use serde_json::Value;

/// The `ccsd` step's default DIIS ring (`[ccsd] diis_space`), which the
/// CCSD and Λ iterations' cases lay out.
pub(crate) const SPACE: usize = 8;

/// All of a device tensor, as a phase's operands name it.
pub(crate) fn whole(of: &impl DeviceSlice<f64>) -> Part<'_, f64> {
    part(of, 0, of.len())
}

/// `fb-cc`'s test data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The frozen-core water's case of `eom_ccsd_terms.json`.
pub(crate) fn case() -> Value {
    let text = std::fs::read_to_string(data().join("eom_ccsd_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz_fc")
        .expect("the frozen-core water")
        .clone()
}

/// The case's `(n_frz, n_act, n_vir, n_aux)`.
pub(crate) fn dims(case: &Value) -> (usize, usize, usize, usize) {
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    (n("frozen"), n("n_act"), n("n_vir"), n("n_aux"))
}

/// A nested JSON array's numbers, row-major.
pub(crate) fn flat(x: &Value) -> Vec<f64> {
    match x {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        v => vec![v.as_f64().expect("a number")],
    }
}

/// The script's right probe pair: `R1_ia = sin(1 + a + v i)` over `o ×
/// v` and `R2 = ½ (g + g swapped)`, `g_ijab = cos(1 + b + v (a + v (j +
/// o i)))`, "swapped" exchanging (i, a) with (j, b), scaled together to a
/// unit 2-norm.
pub(crate) fn probes(o: usize, v: usize) -> (Vec<f64>, Vec<f64>) {
    pair(o, v, 1.0, 1.0)
}

/// The script's left probe pair: [`probes`]' with `2 + 3 k` in place of
/// `1 + k`, `L1_ia = sin(2 + 3 (a + v i))` and `h_ijab = cos(2 + 3 (b +
/// v (a + v (j + o i))))`.
pub(crate) fn left_probes(o: usize, v: usize) -> (Vec<f64>, Vec<f64>) {
    pair(o, v, 2.0, 3.0)
}

/// The script's `probes(o, v, phase, stride)`: `sin(phase + stride k)`
/// singles, symmetrized `cos(phase + stride k)` doubles, at a unit 2-norm.
fn pair(o: usize, v: usize, phase: f64, stride: f64) -> (Vec<f64>, Vec<f64>) {
    let wave = |k: usize| phase + stride * k as f64;
    let p1: Vec<f64> = (0..o * v).map(|k| wave(k).sin()).collect();
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let mut p2 = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let g = |k: usize| wave(k).cos();
                    p2[at(i, j, a, b)] = 0.5 * (g(at(i, j, a, b)) + g(at(j, i, b, a)));
                }
            }
        }
    }
    let norm = p1.iter().chain(&p2).map(|x| x * x).sum::<f64>().sqrt();
    (
        p1.iter().map(|x| x / norm).collect(),
        p2.iter().map(|x| x / norm).collect(),
    )
}

/// The committed MO store at the JSON's orbitals, `(oo, vo, vv)`, each
/// block's slab as the MO store step holds it (`tests/data/
/// eom_mo_store_reference.py`).
pub(crate) fn store() -> [Vec<f64>; 3] {
    ["oo", "vo", "vv"].map(|block| {
        let path = data().join(format!("eom_h2o_ccpvdz_fc_mo_store_{block}.npy"));
        fb_io::npy::read_npy(&path)
            .unwrap_or_else(|e| panic!("{e}; write it with tests/data/eom_mo_store_reference.py"))
            .data
    })
}

/// The case `name` of `ccsd.json`, PySCF's DF-CCSD energies
/// (`ccsd_reference.py`).
pub(crate) fn ccsd_case(name: &str) -> Value {
    let text = std::fs::read_to_string(data().join("ccsd.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The case `name` of `eom_ccsd.json`, PySCF's EOM-CCSD singlet ω
/// (`eom_ccsd_reference.py`).
pub(crate) fn eom_ccsd_case(name: &str) -> Value {
    let text = std::fs::read_to_string(data().join("eom_ccsd.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The CCSD row `row` of `ccsd_mo_store.json`
/// (`eom_mo_store_reference.py`): its MO store `[oo, vo, vv]`, as
/// [`store`]'s, every orbital's energy, and its run directory's E_scf.
pub(crate) fn ccsd_store(row: &str) -> ([Vec<f64>; 3], Vec<f64>, f64) {
    let text = std::fs::read_to_string(data().join("ccsd_mo_store.json")).unwrap();
    let manifest: Value = serde_json::from_str(&text).unwrap();
    let entry = &manifest["rows"][row];
    let read = |file: &Value| {
        let path = data().join(file.as_str().expect("a file name"));
        fb_io::npy::read_npy(&path)
            .unwrap_or_else(|e| panic!("{e}; write it with tests/data/eom_mo_store_reference.py"))
            .data
    };
    let store = ["oo", "vo", "vv"].map(|block| read(&entry["blocks"][block]["file"]));
    let eps = read(&entry["orbital_energies"]);
    (store, eps, entry["scf_energy"].as_f64().unwrap())
}

/// `fb_cc::ccsd::iteration::iterate` over the CCSD row `row`'s store at
/// `ccsd.json`'s case `case`'s dimensions, stopped at `max_iterations`,
/// on GPU 0 of card 0, at the `ccsd` step's widest default cut, its
/// default DIIS ring of [`SPACE`] pairs and the device cases' tolerances,
/// `energy_tolerance` 1e-11 and `amplitude_tolerance` 1e-9, or the
/// `[ccsd] amplitude_tolerance` the case records (`eom_ccsd.json`'s
/// `config`): its result,
/// the row's E_scf and `(t1, t2)` (`tests/ccsd_device.rs`, and the Λ
/// iteration's start in `tests/lambda_device.rs`).
pub(crate) fn ccsd(
    row: &str,
    case: &Value,
    max_iterations: usize,
) -> (Result<Converged>, f64, (Vec<f64>, Vec<f64>)) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let (store, eps, scf) = ccsd_store(row);
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    let (f, o, v, q) = (n("frozen"), n("nocc"), n("nvir"), n("naux"));
    assert_eq!(eps.len(), f + o + v, "{row}: the orbitals");
    assert_eq!(store[1].len(), q * v * (f + o), "{row}: (ai|Q)");
    let cut = Cut::extents(q, (f, o, v)).expect("within 32 bits");
    let phases = cut.phases(cut.wide()).unwrap();
    let t = tenants(&cut, &phases, SPACE);

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("ccsd");
    let mut work = Work::budget(Work::lens(&cut, &phases, 1), &budget);
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd");
    let mut on = [carve(&lease, 0, tenants(&cut, &phases, SPACE))];
    let mut zero = carve_gpu0(&lease, t);

    let guard = GpuResources::new(0, 0);
    let mut gpu = guard.lock().unwrap();
    let ring = ForkStream::new(0);
    let ctx = Context {
        cut,
        phases,
        eps: &eps,
        store: [&store[0], &store[1], &store[2]],
    };
    let (mut t1, mut t2) = (vec![0.0; cut.o * cut.v], vec![0.0; cut.l2()]);
    let ended = iteration::iterate(
        &ctx,
        Gpus {
            guards: &mut [&mut *gpu],
            rings: &[&ring],
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        &mut work,
        Vector {
            singles: &mut t1,
            doubles: &mut t2,
        },
        &iteration::Options {
            energy_tolerance: 1e-11,
            amplitude_tolerance: case["config"]["ccsd"]["amplitude_tolerance"]
                .as_f64()
                .unwrap_or(1e-9),
            max_iterations,
            diis_space: SPACE,
        },
    );
    (ended, scf, (t1, t2))
}

/// The CCSD row `row`'s core Hamiltonian and orbitals, each `n_mo ×
/// n_mo` column-major as the steps hold them on the device
/// (`ccsd_mo_store.json`'s `core_hamiltonian` and `orbitals`).
pub(crate) fn ccsd_core(row: &str) -> (Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(data().join("ccsd_mo_store.json")).unwrap();
    let manifest: Value = serde_json::from_str(&text).unwrap();
    let read = |key: &str| {
        let file = manifest["rows"][row][key].as_str().expect("a file name");
        fb_io::npy::read_npy(&data().join(file))
            .unwrap_or_else(|e| panic!("{e}; write it with tests/data/eom_mo_store_reference.py"))
            .data
    };
    (read("core_hamiltonian"), read("orbitals"))
}

/// The CCSD row `row`'s nuclear repulsion, of its committed geometry
/// (`ccsd_mo_store.json`'s `xyz` and `charge`), as the tree's reader and
/// `fb_basis` form it.
pub(crate) fn ccsd_nuclear_repulsion(row: &str) -> f64 {
    let text = std::fs::read_to_string(data().join("ccsd_mo_store.json")).unwrap();
    let manifest: Value = serde_json::from_str(&text).unwrap();
    let entry = &manifest["rows"][row];
    let path = data().join(entry["xyz"].as_str().expect("a file name"));
    let charge = i32::try_from(entry["charge"].as_i64().unwrap()).unwrap();
    let molecule = fb_io::xyz::read_xyz(&path, charge, 1).unwrap();
    fb_basis::molecule::nuclear_repulsion_energy(&molecule)
}

/// What the CCSD and Λ iterations converge to: the multipliers, the
/// amplitudes and the CCSD correlation energy.
pub(crate) struct Multipliers {
    /// λ1, `n_act × n_vir`.
    pub l1: Vec<f64>,
    /// λ2, `n_act × n_act × n_vir × n_vir`.
    pub l2: Vec<f64>,
    /// t1.
    pub t1: Vec<f64>,
    /// t2.
    pub t2: Vec<f64>,
    /// The CCSD correlation energy.
    pub correlation: f64,
}

/// What the CCSD and Λ iterations converge to over the CCSD row `row` at
/// `ccsd.json`'s case `case`'s dimensions: [`ccsd`] for t, then
/// `fb_cc::ccsd::lambda::iterate` on GPU 0 of card 0 at the
/// `ccsd_lambda` step's widest default cut, its default `tolerance`,
/// 1e-9, and [`SPACE`] pairs, from the row's core Hamiltonian and orbitals
/// ([`ccsd_core`]) (`tests/lambda_device.rs`, and the densities' inputs in
/// `tests/density_device.rs`).
pub(crate) fn lambda(row: &str, case: &Value) -> Multipliers {
    let (ended, _, (t1, t2)) = ccsd(row, case, 100);
    let correlation = ended.expect("the CCSD iteration converges").correlation;
    let (store, eps, _) = ccsd_store(row);
    let (core_h, c_mo) = ccsd_core(row);
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    let (f, o, v, q) = (n("frozen"), n("nocc"), n("nvir"), n("naux"));
    let cut = Cut::extents(q, (f, o, v)).expect("within 32 bits");
    let phases = lambda::phases(&cut, lambda::wide(&cut)).unwrap();
    let t = lambda::layout_of(&cut, &phases, SPACE);

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("ccsd_lambda");
    let guard = GpuResources::new(0, 0);
    let mut gpu = guard.lock().unwrap();
    let (core_h, c_mo) = (
        upload(&budget, 0, gpu.stream(), &core_h).unwrap(),
        upload(&budget, 0, gpu.stream(), &c_mo).unwrap(),
    );
    let mut work = lambda::Work::budget(lambda::Work::lens(&cut, &phases), &budget);
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd_lambda"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd_lambda");
    let mut on = [lambda::gpu_of(
        &lease,
        0,
        lambda::layout_of(&cut, &phases, SPACE),
    )];
    let mut zero = lambda::gpu0_of(&lease, t);
    let ring = ForkStream::new(0);
    let ctx = lambda::Context {
        cut,
        phases,
        eps: &eps,
        store: [&store[0], &store[1], &store[2]],
    };
    let (mut l1, mut l2) = (vec![0.0; o * v], vec![0.0; cut.l2()]);
    let ended = lambda::iterate(
        &ctx,
        Gpus {
            guards: &mut [&mut *gpu],
            rings: &[&ring],
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        &mut work,
        lambda::Start {
            t: Vector {
                singles: &t1,
                doubles: &t2,
            },
            core_h: &core_h,
            c_mo: &c_mo,
        },
        Vector {
            singles: &mut l1,
            doubles: &mut l2,
        },
        &lambda::Options {
            tolerance: 1e-9,
            max_iterations: 100,
            diis_space: SPACE,
        },
    )
    .expect("the Λ iteration converges");
    println!(
        "{row}: {} Λ iterations; {:?}",
        ended.iterations,
        (ended.update, ended.update_norm)
    );
    Multipliers {
        l1,
        l2,
        t1,
        t2,
        correlation,
    }
}

/// The case `name` of `ccsd_gradient.json`, PySCF's DF-CCSD gradient,
/// Λ and density references (`ccsd_gradient_reference.py`).
pub(crate) fn ccsd_gradient_case(name: &str) -> Value {
    let text = std::fs::read_to_string(data().join("ccsd_gradient.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The dress phase's host ends, `[oo, vo, ov, vv, shares]` in
/// [`Dressed`]'s layouts, on GPU 0 in one share: the dress at `t1`, or
/// with `along` the first-order dress along that singles vector.
pub(crate) fn dress(
    phase: &DressPhase,
    (budget, gpu, ring): (&Budget<'_>, &GpuResources, &ForkStream),
    store: [&[f64]; 3],
    t1: &[f64],
    along: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    let mut host: Vec<Vec<f64>> = (phase.host_lens().iter())
        .map(|&l| vec![f64::NAN; l])
        .collect();
    {
        let [oo, vo, ov, vv, shares] = &mut host[..] else {
            unreachable!()
        };
        let out = Mutex::new(Dressed {
            oo,
            vo,
            ov,
            vv,
            shares,
        });
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let share = Share {
            k: 0,
            n_gpus: 1,
            gpu,
            ring,
        };
        let (from, scratch) = (Undressed { store, t1 }, &mut scratch);
        let to = Ends {
            host: &out,
            vv: None,
        };
        match along {
            None => phase.run_share(share, staging, from, scratch, to),
            Some(r1) => phase.run_first_order_share(share, staging, from, r1, scratch, to),
        }
        .unwrap();
    }
    host
}

/// `x`'s misses against the script's summary `want` of it, each relative
/// to the summary's norm: of its 2-norm; of its largest magnitude; and of
/// its probe, its row-major contraction with `sin(k + 1)`, over the
/// probe's own norm too (Cauchy–Schwarz on a difference of that size).
pub(crate) fn misses(x: &[f64], want: &Value) -> [f64; 3] {
    let norm = x.iter().map(|y| y * y).sum::<f64>().sqrt();
    let largest = max_abs(x);
    let sines = (0..x.len()).map(|k| (1.0 + k as f64).sin());
    let s_norm = sines.clone().map(|s| s * s).sum::<f64>().sqrt();
    let probe: f64 = sines.zip(x).map(|(s, y)| s * y).sum();
    let (w_norm, w_largest, w_probe) = (
        want["norm"].as_f64().unwrap(),
        want["largest"].as_f64().unwrap(),
        want["probe"].as_f64().unwrap(),
    );
    [
        (norm - w_norm).abs() / w_norm,
        (largest - w_largest).abs() / w_norm,
        (probe - w_probe).abs() / (w_norm * s_norm),
    ]
}

/// The script's h in its orbitals, `diag(ε) − G`, `G_pq = Σ_Q B_Q,pq 2
/// Σ_k B_Q,kk − Σ_Qk B_Q,pk B_Q,kq` over the `n_occ` occupied orbitals,
/// from the MO store's blocks: `n_mo × n_mo` row-major. The fitted Fock
/// matrix of these orbitals is then `diag(ε)`, as the dress phase's F̃
/// takes it.
pub(crate) fn h_mo(eps: &[f64], n_occ: usize, n_aux: usize, [oo, vo, vv]: [&[f64]; 3]) -> Vec<f64> {
    let n = eps.len();
    let v = n - n_occ;
    let mut b = vec![0.0; n_aux * n * n];
    for (q, row) in b.chunks_exact_mut(n * n).enumerate() {
        let mut put = |p: usize, r: usize, x: f64| {
            row[p * n + r] = x;
            row[r * n + p] = x;
        };
        let at = &oo[q * triangle_len(n_occ)..];
        for i in 0..n_occ {
            for j in 0..=i {
                put(i, j, at[lower_index(i, j)]);
            }
        }
        let at = &vo[q * v * n_occ..];
        for i in 0..n_occ {
            for a in 0..v {
                put(n_occ + a, i, at[a + v * i]);
            }
        }
        let at = &vv[q * triangle_len(v)..];
        for a in 0..v {
            for c in 0..=a {
                put(n_occ + a, n_occ + c, at[lower_index(a, c)]);
            }
        }
    }
    let mut h = vec![0.0; n * n];
    (0..n).for_each(|p| h[p * (n + 1)] = eps[p]);
    for row in b.chunks_exact(n * n) {
        let j: f64 = (0..n_occ).map(|k| row[k * (n + 1)]).sum();
        for p in 0..n {
            for r in 0..n {
                let k: f64 = (0..n_occ).map(|k| row[p * n + k] * row[k * n + r]).sum();
                h[p * n + r] -= 2.0 * j * row[p * n + r] - k;
            }
        }
    }
    h
}

/// What the amplitudes' turn has on the host beside the dress, at `t2`
/// over `(f, o, v, n_aux)`: `u = 2 t2 − t2ᵀ`, `(ia|jb)` at `[i, j, a, b]`
/// from the undressed `B_ov` (`ov`, [`Dressed`]'s layout), and F̃'s
/// blocks as the residual phase takes them, `F̃_ov` (`o × v`), `F′_oo =
/// F̃_oo + Φ_oo` (`[k, j]`) and `F′_vv = F̃_vv − Φ_vv` (`[b, c]`), Φ at
/// `t2` (`docs/ccsd.md`, "The residuals").
pub(crate) fn turn_blocks(
    (f, o, v, q): (usize, usize, usize, usize),
    t2: &[f64],
    ov: &[f64],
    fock: &[f64],
) -> (Vec<f64>, Vec<f64>, [Vec<f64>; 3]) {
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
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
    let (mut phi_vv, mut phi_oo) = (vec![0.0; v * v], vec![0.0; o * o]);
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
    let [f_ov, _, fp_oo, fp_vv] = fock_blocks((f, o, v), fock, &phi_oo, &phi_vv);
    (u, g, [f_ov, fp_oo, fp_vv])
}

/// The `n_mo × n_mo` Fock matrix `fock`'s blocks over the active orbitals
/// of `(f, o, v)`, as the residual and right phases take them: `F_ov` (`o
/// × v`), `F_vo` (`v × o`, `[c, k]`), `F_oo + oo_add` (`[k, j]`) and
/// `F_vv − vv_less` (`[b, c]`); F′'s at Φ, F′ˣ's at Φᴿ.
pub(crate) fn fock_blocks(
    (f, o, v): (usize, usize, usize),
    fock: &[f64],
    oo_add: &[f64],
    vv_less: &[f64],
) -> [Vec<f64>; 4] {
    let (n, nocc) = (f + o + v, f + o);
    let (mut f_ov, mut f_vo) = (vec![0.0; o * v], vec![0.0; v * o]);
    let (mut f_oo, mut f_vv) = (vec![0.0; o * o], vec![0.0; v * v]);
    for k in 0..o {
        for c in 0..v {
            f_ov[c + v * k] = fock[(f + k) * n + nocc + c];
            f_vo[k + o * c] = fock[(nocc + c) * n + f + k];
        }
        for j in 0..o {
            f_oo[j + o * k] = fock[(f + k) * n + f + j] + oo_add[j + o * k];
        }
    }
    for b in 0..v {
        for c in 0..v {
            f_vv[c + v * b] = fock[(nocc + b) * n + nocc + c] - vv_less[c + v * b];
        }
    }
    [f_ov, f_vo, f_oo, f_vv]
}

/// One coordinate of a row's first-order harness
/// (`tests/data/ccsd_hessian_harness_reference.py`, whose docstring is
/// each quantity's definition and layout), in the row's committed
/// orbitals.
pub(crate) struct FirstOrder {
    /// `3 A + k`.
    pub coordinate: usize,
    /// B^x, the half gauge's, `[oo, vo, vv]` in [`ccsd_store`]'s layouts.
    pub b: [Vec<f64>; 3],
    /// β^x, the r-gauge's, as `b`.
    pub beta: [Vec<f64>; 3],
    /// U^x, `n_mo × n_mo` column-major.
    pub u: Vec<f64>,
    /// h^x, as `u`.
    pub h: Vec<f64>,
    /// The SCF's first-order Fock matrix F^x, as `u`.
    pub fock: Vec<f64>,
    /// ξ^x, `o v + o² v²`: t1 `[i, a]`, then t2 `[i, j, a, b]`.
    pub xi: Vec<f64>,
    /// The dense t^x, as `xi`.
    pub t: Vec<f64>,
}

/// The CCSD row `row`'s case of `ccsd_hessian_harness.json`, its frozen
/// count, counts and found values, and its coordinates' first-order
/// quantities, each a slab of the row's files.
pub(crate) fn harness(row: &str) -> (Value, Vec<FirstOrder>) {
    let text = std::fs::read_to_string(data().join("ccsd_hessian_harness.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == row)
        .unwrap_or_else(|| panic!("no harness row {row}"))
        .clone();
    let coordinates: Vec<usize> = (case["coordinates"].as_array().unwrap().iter())
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let slabs = |file: &Value| -> Vec<Vec<f64>> {
        let path = data().join(file.as_str().expect("a file name"));
        let array = fb_io::npy::read_npy(&path).unwrap_or_else(|e| {
            panic!("{e}; write it with tests/data/ccsd_hessian_harness_reference.py")
        });
        assert_eq!(array.shape.last(), Some(&coordinates.len()), "{path:?}");
        let len = array.data.len() / coordinates.len();
        array.data.chunks_exact(len).map(<[f64]>::to_vec).collect()
    };
    let files = &case["files"];
    let blocks = |key: &str| ["oo", "vo", "vv"].map(|b| slabs(&files[key][b]));
    let [b, beta] = ["b", "beta"].map(blocks);
    let [u, h, fock, xi, t] = ["u", "h", "fock", "xi", "t"].map(|key| slabs(&files[key]));
    let points = (coordinates.iter().enumerate())
        .map(|(k, &coordinate)| FirstOrder {
            coordinate,
            b: [0, 1, 2].map(|i| b[i][k].clone()),
            beta: [0, 1, 2].map(|i| beta[i][k].clone()),
            u: u[k].clone(),
            h: h[k].clone(),
            fock: fock[k].clone(),
            xi: xi[k].clone(),
            t: t[k].clone(),
        })
        .collect();
    (case, points)
}
