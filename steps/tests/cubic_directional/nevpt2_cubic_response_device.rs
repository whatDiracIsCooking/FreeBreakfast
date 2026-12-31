//! `nevpt2_cubic_response` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Steps", "The bars"): b^A, z^c,A, (Z, z)^A and the parts past k = 3 at
//! `fb-mrpt`'s cubic
//! harness point (`tests/data/nevpt2_cubic_point/`), the skew water in
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over [2, 3, 5, 6], one root, SC and
//! PC (`[hessian] pc_floor` its default, the harness's). The
//! SCF and the CASSCF are loaded from the `h2o_skew_ccpvdz` run directory,
//! whose CASSCF is the point's; `nevpt2_response`, the Hessian's chain to
//! `nevpt2_hessian_response` and the step run, through a plan built by
//! hand: `[cubic]` beside `[nevpt2]` plans nothing yet past setup.
//!
//! - **Check (a)**: along the water's six in-plane coordinates (`[hessian]
//!   coordinates`, two orthonormal in-plane directions an atom: the point
//!   is Cs, and an in-plane line keeps every orbital in its irrep, so b's
//!   rows across the irreps zero, as the harness's SC arrays hold), each
//!   output against the harness's Cartesian array taken along the same
//!   rows, Σ_x Q_ix R_x, its bar Σ_x |Q_ix| bar_x: b^A against `b_sc.npy`
//!   within twice its error bar; z^c,A against `zcx_sc.npy` within twice
//!   its bar on the inactive pairs; (Z, z)^A against `responses_zx_sc.npy`
//!   within twice its bar plus ‖A⁻¹‖ τ (`responses.json`'s record), each
//!   column's residual under τ. The eight parts plus the committed k = 3
//!   (`k3_relaxed_sc.npy` and `k3_adjoint_sc.npy`), summed and symmetrized
//!   (the mean over the six orders of the contraction, as the assembly's
//!   sum), against `total_sc.npy`'s
//!   aᵀ R(v) b along `total.json`'s SC directions, pairs and v (all in the
//!   plane, so the parts' projection onto it is no change), within the
//!   assembly's bar: twice the reference's bar and k = 3's (their bars
//!   through |P| on every index and |a| |b| |v|) plus S. The rows the harness keeps alone under SC
//!   are those its b holds: a row it zeroes moves the point out of its
//!   irrep. Under PC, along the nine unit Cartesians (Q = 1, so P is no
//!   change) and the reference's PC directions, the parts plus
//!   `k3_relaxed_pc.npy` and `k3_adjoint_pc.npy` against `total_pc.npy`
//!   within the same bar plus the kept span's (`total.json`'s `record.pc`,
//!   `kept`: ε over the least kept of R(v)'s largest). The harness's point
//!   is in its own gauge, each canonical
//!   orbital's sign and the root's read off fixed random vectors
//!   (`common/reference_point.rs`' `GAUGE`); the step's are the run
//!   directory's, so each row is taken into that gauge first, an orbital
//!   pair's by its two orbitals' signs and a determinant's by the root's
//!   sign and the parity of its flipped active orbitals.
//! - **The SC refusal**: a triatomic stays planar along every line, so no
//!   coordinate of the water empties a perturber; the refusal is the Cs
//!   ammonia's (`tests/data/nevpt2_hessian/nh3_cs_sto3g.toml`, CAS(2,2),
//!   STO-3G), along its golden's first A′ coordinate and the A″ one every
//!   refused pair of its Hessian holds (`nevpt2_sc_nh3_refusal_device.rs`):
//!   one breaking coordinate has no pair for the Hessian to refuse, and the
//!   step refuses, `Numerical`, naming it and not the A′ one, before its
//!   solves (`docs/nevpt2_cubic.md`, "Where there is no cubic").
//! - **The round trip** through the step's files is the ammonia's too,
//!   along the A′ coordinate alone.
//!
//! The plan's budget holds at its peak: the ledger's own check, on every
//! run.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs, plans and host checks, outside any step's body; the harness waits"
)]

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::bits;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, CoreHamiltonianStep, DfHessian, EriStep,
    GuessStep, HessianShellStep, MainBus, MetricStep, Nevpt2CubicResponseStep,
    Nevpt2HessianResponseStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

use crate::common;

/// The run directory the SCF and the CASSCF load from.
const CASE: &str = "h2o_skew_ccpvdz";
/// The harness's gauge: the orbitals' seed and the root's.
const GAUGE: [u64; 2] = [40_310, 40_311];
/// The core orbitals.
const NC: usize = 3;
/// The active orbitals, over two α and two β electrons.
const NA: usize = 4;
const ELECTRONS: usize = 2;

/// `fb-mrpt`'s harness point's file `file`.
fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// The harness array `name` in C order, and its shape.
fn array(name: &str) -> (Vec<usize>, Vec<f64>) {
    let file = point(name);
    let shape = fb_io::npy::read_npy_shape(&file).unwrap();
    let mut a = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&file, &shape, &mut a).unwrap();
    (shape, a)
}

/// The water's atoms, from the run's geometry.
fn atoms() -> Vec<[f64; 3]> {
    let xyz = std::fs::read_to_string(common::runs().join(format!("{CASE}.xyz"))).unwrap();
    (xyz.lines().skip(2))
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = (l.split_whitespace().skip(1))
                .map(|t| t.parse().unwrap())
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    a.map(|v| v / norm)
}

/// The water's in-plane rows, two orthonormal directions an atom.
fn plane() -> Vec<Vec<f64>> {
    let at = atoms();
    let e1 = unit(sub(at[1], at[0]));
    let normal = unit(cross(e1, sub(at[2], at[0])));
    let e2 = unit(cross(normal, e1));
    let x = 3 * at.len();
    let mut rows = Vec::new();
    for atom in 0..at.len() {
        for e in [e1, e2] {
            let mut row = vec![0.0; x];
            row[3 * atom..3 * atom + 3].copy_from_slice(&e);
            rows.push(row);
        }
    }
    rows
}

/// The case's tables under `contraction`, `[hessian] coordinates` the
/// `rows`.
fn config(rows: &[Vec<f64>], contraction: &str) -> Config {
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"{contraction}\"\n[hessian]\ncoordinates = {rows:?}\n"
    );
    common::loaded(CASE, &tables)
}

/// The chain to the step, by hand, run on the card: the plan, or the
/// run's error.
// FULL CHAIN: `[cubic]` beside `[nevpt2]` plans no step past setup yet, so
// the plan is built by hand over `common::loaded`'s config.
fn ran(config: Config) -> Result<Plan<MainBus>, String> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep)
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(CasscfHessianResponseStep)
        .add(Nevpt2HessianResponseStep)
        .add(Nevpt2CubicResponseStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    if let Some(dir) = &bus.shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus).expect("the plan builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).map_err(|e| e.to_string())?;
    Ok(plan)
}

/// The sign of `v`'s projection on the fixed random vector of `seed`, the
/// harness's gauge rule (`common/water.rs`' `gauge_sign`).
fn gauge_sign(seed: u64, v: &[f64]) -> f64 {
    let along: f64 = (common::fd::direction(seed, v.len()).iter())
        .zip(v)
        .map(|(r, x)| r * x)
        .sum();
    assert!(
        along.abs() >= 1e-6,
        "a projection of {along:e} reads no sign"
    );
    along.signum()
}

/// The step's frame taken into the harness's: each orbital's sign, and
/// each determinant's, the root's sign times the parity of its flipped
/// active orbitals.
struct Gauge {
    orbital: Vec<f64>,
    determinant: Vec<f64>,
}

impl Gauge {
    /// The run directory's orbitals and root in the harness's gauge.
    fn read() -> Self {
        let dir = common::runs().join(CASE);
        let c = fb_io::npy::read_npy(&dir.join("casscf_orbitals.npy")).unwrap();
        let n = c.shape[0];
        let orbital: Vec<f64> = (c.data.chunks_exact(n))
            .map(|column| gauge_sign(GAUGE[0], column))
            .collect();
        let flipped = (0..NA)
            .filter(|&t| orbital[NC + t] < 0.0)
            .fold(0_u64, |bits, t| bits | 1 << t);
        // Every string of the electrons in the active orbitals, ascending,
        // the CI's order (PySCF's `cistring`'s).
        let parity: Vec<f64> = (0_u64..1 << NA)
            .filter(|s| s.count_ones() as usize == ELECTRONS)
            .map(|s| {
                if (s & flipped).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect();
        let ci = fb_io::npy::read_npy(&dir.join("casscf_ci.npy"))
            .unwrap()
            .data;
        let nb = parity.len();
        let mut determinant: Vec<f64> = (0..ci.len())
            .map(|i| parity[i / nb] * parity[i % nb])
            .collect();
        let turned: Vec<f64> = ci.iter().zip(&determinant).map(|(c, p)| c * p).collect();
        let root = gauge_sign(GAUGE[1], &turned);
        determinant.iter_mut().for_each(|d| *d *= root);
        Self {
            orbital,
            determinant,
        }
    }

    /// An orbital pair's sign.
    fn pair(&self, p: usize, q: usize) -> f64 {
        self.orbital[p] * self.orbital[q]
    }
}

/// The harness's Cartesian array `reference` (value then bar, each `[x][row]`
/// or `[row][x]` by `rows_first`) taken along the k rows of `q`: the
/// value and the bar of `row` at coordinate `i`.
fn along(
    q: &[Vec<f64>],
    (value, bar): (&[f64], &[f64]),
    (rows, rows_first): (usize, bool),
    (i, row): (usize, usize),
) -> (f64, f64) {
    let x = q[i].len();
    let at = |c: usize| {
        if rows_first {
            row * x + c
        } else {
            c * rows + row
        }
    };
    let want = (0..x).map(|c| q[i][c] * value[at(c)]).sum();
    let bar = (0..x).map(|c| q[i][c].abs() * bar[at(c)]).sum();
    (want, bar)
}

/// Σ_ABC a_A b_B c_C t_ABC.
fn along_cube(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            for (k, z) in c.iter().enumerate() {
                sum += x * y * z * t[(i * n + j) * n + k];
            }
        }
    }
    sum
}

/// `t`, `n³`, through `p` (`n × n`) on every index.
fn through(t: &[f64], p: &[f64], n: usize) -> Vec<f64> {
    let mut t = t.to_vec();
    for axis in 0..3 {
        let stride = n.pow(2 - axis);
        let next: Vec<f64> = (0..t.len())
            .map(|e| {
                let (hi, i, lo) = (e / (stride * n), e / stride % n, e % stride);
                (0..n)
                    .map(|j| p[i * n + j] * t[(hi * n + j) * stride + lo])
                    .sum()
            })
            .collect();
        t = next;
    }
    t
}

/// The parts' half of check (a) (the module's doc).
fn the_parts_are_the_total(out: &fb_steps::Nevpt2CubicResponseOutput, q: &[Vec<f64>], tag: &str) {
    let x = q[0].len();
    let n3 = x.pow(3);
    let k3 = |set: &str| {
        let (shape, v) = array(set);
        assert_eq!(shape, [5, x, x, x], "{set}'s shape");
        (v[..n3].to_vec(), v[n3..2 * n3].to_vec())
    };
    let (e3, e3_bar) = k3(&format!("k3_relaxed_{tag}.npy"));
    let (skeleton, skeleton_bar) = k3(&format!("k3_adjoint_{tag}.npy"));
    let mut total = vec![0.0; n3];
    for t in [&e3[..], &skeleton[..]]
        .into_iter()
        .chain(out.parts().map(|(_, t)| t))
    {
        total.iter_mut().zip(t).for_each(|(s, v)| *s += v);
    }
    // The symmetrized sum along (a, b, c): the mean over the six orders.
    let symmetric = |(a, b, c): (&[f64], &[f64], &[f64])| {
        let orders = [
            (a, b, c),
            (a, c, b),
            (b, a, c),
            (b, c, a),
            (c, a, b),
            (c, b, a),
        ];
        orders
            .into_iter()
            .map(|d| along_cube(&total, d))
            .sum::<f64>()
            / 6.0
    };
    let abs_p: Vec<f64> = (0..x * x)
        .map(|e| q.iter().map(|r| r[e / x] * r[e % x]).sum::<f64>().abs())
        .collect();
    let bars = [e3_bar, skeleton_bar].map(|b| through(&b, &abs_p, x));
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(point("total.json")).unwrap()).unwrap();
    let sc = &record["record"][tag];
    let vector = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let dirs: Vec<Vec<f64>> = sc["directions"]
        .as_array()
        .unwrap()
        .iter()
        .map(vector)
        .collect();
    let v = vector(&sc["v"]);
    let s = sc["s"].as_f64().unwrap() + sc["kept"].as_f64().unwrap();
    let (shape, reference) = array(&format!("total_{tag}.npy"));
    let width = shape[1];
    let abs = |d: &[f64]| d.iter().map(|e| e.abs()).collect::<Vec<f64>>();
    println!("the product's raw asymmetry {:.3e}", out.asymmetry());
    let pairs = record["record"]["layout"]["pairs"].as_array().unwrap();
    for (row, pair) in pairs.iter().enumerate() {
        let (i, j) = (
            pair[0].as_u64().unwrap() as usize,
            pair[1].as_u64().unwrap() as usize,
        );
        let d = (&dirs[i][..], &dirs[j][..], &v[..]);
        let value = symmetric(d);
        let (want, want_bar) = (reference[row * width + 6], reference[row * width + 7]);
        let (aa, ab, av) = (abs(d.0), abs(d.1), abs(d.2));
        let k3_bar: f64 = bars.iter().map(|b| along_cube(b, (&aa, &ab, &av))).sum();
        let allowance = 2.0 * (want_bar + k3_bar) + s;
        let miss = (value - want).abs();
        let shares: Vec<String> = out
            .parts()
            .map(|(name, t)| format!("{name} {:+.6e}", along_cube(t, d)))
            .collect();
        println!(
            "({i}, {j}): {value:+.10e} against {want:+.10e} ± {want_bar:.2e}, miss {miss:.3e}, \
             {:.3} of the allowance {allowance:.3e} (k = 3's bars {k3_bar:.2e}, S {s:.2e}); {}",
            miss / allowance,
            shares.join(", ")
        );
        assert!(
            miss <= allowance,
            "({i}, {j}): the parts' sum {value:e} against the reference {want:e}, off {miss:e}, \
             past {allowance:e}"
        );
    }
}

/// Check (a) (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_responses_and_the_parts_at_the_harness_point_are_its_arrays_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let x = 3 * atoms().len();
    let cartesians: Vec<Vec<f64>> = (0..x)
        .map(|c| (0..x).map(|e| f64::from(u8::from(e == c))).collect())
        .collect();
    for contraction in ["sc", "pc"] {
        let start = Instant::now();
        let q = match contraction {
            "sc" => plane(),
            _ => cartesians.clone(),
        };
        let config = config(&q, contraction);
        let tau = config.options::<CasscfStep>().response_tolerance;
        let plan = ran(config).expect("the chain runs");
        let seconds = start.elapsed().as_secs_f64();
        let out = plan.output(Nevpt2CubicResponseStep);
        println!("{contraction}: the chain {seconds:.1} s");
        if contraction == "sc" {
            the_responses_are_its_arrays(&out, &q, tau);
        }
        the_parts_are_the_total(&out, &q, contraction);
    }
}

/// The SC responses' half of check (a) (the module's doc).
#[expect(
    clippy::too_many_lines,
    reason = "every response of the one run against its array, over the same index maps"
)]
fn the_responses_are_its_arrays(
    out: &fb_steps::Nevpt2CubicResponseOutput,
    q: &[Vec<f64>],
    tau: f64,
) {
    let (residuals, products) = out.residuals();
    for (i, (r, p)) in residuals.iter().zip(products).enumerate() {
        println!("coordinate {i}: unreduced residual {r:.3e} after {p} products");
        assert!(
            *r <= tau,
            "coordinate {i}'s residual {r:e} past τ = {tau:e}"
        );
    }
    let gauge = Gauge::read();
    let m = gauge.orbital.len();
    let m2 = m * m;
    // The packed pairs' orbitals: for q in a space, p over every later
    // space's orbitals, q outer (`fb_mcscf::orbital_pairs`' order).
    let occupied = NC + NA;
    let packed: Vec<(usize, usize)> = (0..occupied)
        .flat_map(|qq| {
            let from = if qq < NC { NC } else { occupied };
            (from..m).map(move |p| (p, qq))
        })
        .collect();
    let count = packed.len();
    let dim = gauge.determinant.len();
    let per = count + dim;
    let space = |p: usize| usize::from(p >= NC) + usize::from(p >= NC + NA);
    let inactive: Vec<(usize, usize)> = (0..m)
        .flat_map(|qq| (qq + 1..m).map(move |p| (p, qq)))
        .filter(|&(p, qq)| space(p) == space(qq) && space(p) != 1)
        .collect();
    let sign = |row: usize| match row {
        r if r < count => gauge.pair(packed[r].0, packed[r].1),
        r if r < per => gauge.determinant[r - count],
        r => gauge.pair(inactive[r - per].0, inactive[r - per].1),
    };
    let k = q.len();

    // b^A, the rows the harness's b holds.
    let (shape, b) = array("b_sc.npy");
    let (_, b_bar) = array("b_sc_error_bar.npy");
    let (n_param, x) = (shape[0], shape[1]);
    assert_eq!(n_param, per + inactive.len(), "b's rows");
    let kept: Vec<bool> = (0..n_param)
        .map(|r| (0..x).any(|c| b[r * x + c] != 0.0))
        .collect();
    let (mut worst, mut checked, mut out_of_irrep) = (0.0_f64, 0, 0.0_f64);
    for i in 0..k {
        let column = &out.b()[i * (per + m2)..(i + 1) * (per + m2)];
        for r in 0..n_param {
            let got = sign(r)
                * match r < per {
                    true => column[r],
                    false => column[per + inactive[r - per].0 + m * inactive[r - per].1],
                };
            if !kept[r] {
                out_of_irrep = out_of_irrep.max(got.abs());
                continue;
            }
            let (want, bar) = along(q, (&b, &b_bar), (n_param, true), (i, r));
            let allowed = 2.0 * bar;
            let ratio = (got - want).abs() / allowed;
            assert!(
                ratio <= 1.0,
                "b^A row {r}, coordinate {i}: {got:e} against {want:e}, bar {bar:e}"
            );
            worst = worst.max(ratio);
            checked += 1;
        }
    }
    println!(
        "b^A: {checked} components, at most {worst:.2e} of twice the bar; the rows out of the \
         irrep at most {out_of_irrep:.2e}"
    );

    // z^c,A on the in-irrep inactive pairs, both orders.
    let (shape, zcx) = array("zcx_sc.npy");
    assert_eq!(shape, [2, x, m2], "zcx's layout");
    let (want_zc, bar_zc) = zcx.split_at(x * m2);
    let (mut worst, mut checked, mut at) = (0.0_f64, 0, (0.0, 0.0, 0.0));
    for i in 0..k {
        for (o, &(p, qq)) in inactive.iter().enumerate() {
            if !kept[per + o] {
                continue;
            }
            for e in [p + m * qq, qq + m * p] {
                let got = gauge.pair(p, qq) * out.zc()[i * m2 + e];
                let (want, bar) = along(q, (want_zc, bar_zc), (m2, false), (i, e));
                let allowed = 2.0 * bar;
                let ratio = (got - want).abs() / allowed;
                assert!(
                    ratio <= 1.0,
                    "z^c,A ({p}, {qq}), coordinate {i}: {got:e} against {want:e}, bar {bar:e}"
                );
                if ratio > worst {
                    (worst, at) = (ratio, (got, want, bar));
                }
                checked += 1;
            }
        }
    }
    println!(
        "z^c,A: {checked} components, at most {worst:.2e} of twice the bar ({:.6e} against \
         {:.6e}, bar {:.2e})",
        at.0, at.1, at.2
    );

    // (Z, z)^A, the in-irrep orbital rows and every root row.
    let (shape, zx) = array("responses_zx_sc.npy");
    assert_eq!(shape, [2, x, per], "zx's layout");
    let (want_z, bar_z) = zx.split_at(x * per);
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(point("responses.json")).unwrap()).unwrap();
    let inverse_norm = record["record"]["sc"]["inverse_norm"].as_f64().unwrap();
    let (mut worst, mut checked) = (0.0_f64, 0);
    for i in 0..k {
        for r in (0..per).filter(|&r| kept[r] || r >= count) {
            let got = sign(r) * out.z()[i * per + r];
            let (want, bar) = along(q, (want_z, bar_z), (per, false), (i, r));
            let allowed = 2.0 * bar + inverse_norm * tau;
            let ratio = (got - want).abs() / allowed;
            assert!(
                ratio <= 1.0,
                "(Z, z)^A row {r}, coordinate {i}: {got:e} against {want:e}, allowed {allowed:e}"
            );
            worst = worst.max(ratio);
            checked += 1;
        }
    }
    println!(
        "(Z, z)^A: {checked} components, at most {worst:.2e} of twice the bar plus ‖A⁻¹‖ τ \
         ({inverse_norm:.2} × {tau:e}); max |z^c,A| {:.3e}",
        out.max_zc()
    );
}

/// The Cs ammonia's SC chain along the rows `at` of its golden's
/// symmetry-adapted coordinates, 0 its first A′ one and 8 an A″ one, with
/// `tables` after its own.
// FULL CHAIN: the ammonia's SCF and CASSCF in STO-3G take a fraction of a
// second, and two cases here read it: a run directory's guard, about
// 0.6 s, costs what it would save.
fn ammonia(at: &[usize], tables: &str) -> Config {
    let dir = common::data("nevpt2_hessian");
    let golden: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../mcscf/gpu/tests/data/nevpt2_hessian/nh3_cs_sto3g.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let irreps = &golden["coordinates"]["irreps"];
    assert_eq!(
        (irreps[0].as_str(), irreps[8].as_str()),
        (Some("A'"), Some("A''"))
    );
    let vectors: Vec<Vec<f64>> =
        serde_json::from_value(golden["coordinates"]["vectors"].clone()).unwrap();
    let rows: Vec<&Vec<f64>> = at.iter().map(|&i| &vectors[i]).collect();
    let text = std::fs::read_to_string(dir.join("nh3_cs_sto3g.toml")).unwrap();
    let text = format!("{text}[hessian]\ncoordinates = {rows:?}\n{tables}");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.resources.nan_fill = true;
    config
}

/// The SC refusal (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_refuses_the_ammonias_a2_coordinate_and_names_it_alone() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let mut config = ammonia(&[0, 8], "");
    config.output = Some(common::fresh_output("nevpt2_cubic_response_refusal"));
    let Err(message) = ran(config) else {
        panic!("SC refuses the A″ coordinate");
    };
    println!("{message}");
    assert!(
        message.contains("nevpt2_cubic_response: under SC, coordinate 1 (")
            && !message.contains("coordinate 0")
            && message.contains("populate a perturber empty by symmetry")
            && message.contains("use PC"),
        "{message}"
    );
}

/// The step's files.
const FILES: [&str; 12] = [
    "nevpt2_cubic_response.json",
    "nevpt2_cubic_response_b.npy",
    "nevpt2_cubic_response_zc.npy",
    "nevpt2_cubic_response_z.npy",
    "nevpt2_cubic_response_cas.npy",
    "nevpt2_cubic_response_z_terms.npy",
    "nevpt2_cubic_response_skeleton_second.npy",
    "nevpt2_cubic_response_rotation.npy",
    "nevpt2_cubic_response_product.npy",
    "nevpt2_cubic_response_koo_rows.npy",
    "nevpt2_cubic_response_multiplier_z.npy",
    "nevpt2_cubic_response_multiplier_zc.npy",
];

/// The round trip (`docs/step_files.md`, "The round-trip tests") on the
/// Cs ammonia under SC along its first A′ coordinate: the first run writes
/// the step's files beside the SCF's and the CASSCF's, a second plan loads
/// all three from them, and each loaded array and scalar is the writer's
/// bitwise. Every array and part it writes holds an element past the
/// solve's tolerance, so none is compared as zeros or round-off.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_the_responses_and_the_parts_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let first = common::fresh_output("nevpt2_cubic_response_ran");
    let mut writing = ammonia(&[0], "[nevpt2_cubic_response]\nwrite = true\n");
    writing.output = Some(first.clone());
    let tau = writing.options::<CasscfStep>().response_tolerance;
    let start = Instant::now();
    let plan = ran(writing).expect("the writing chain runs");
    println!("the writing chain {:.1} s", start.elapsed().as_secs_f64());
    let held = |plan: &Plan<MainBus>| {
        let out = plan.output(Nevpt2CubicResponseStep);
        let (residuals, products) = out.residuals();
        let parts: Vec<Vec<u64>> = out.parts().map(|(_, t)| bits(t)).collect();
        (
            [
                bits(out.b()),
                bits(out.zc()),
                bits(out.z()),
                bits(residuals),
            ],
            parts,
            (
                products.to_vec(),
                out.max_zc().to_bits(),
                out.asymmetry().to_bits(),
            ),
        )
    };
    let written = held(&plan);
    {
        let out = plan.output(Nevpt2CubicResponseStep);
        let largest: Vec<(&str, f64)> = [("b", out.b()), ("zc", out.zc()), ("z", out.z())]
            .into_iter()
            .chain(out.parts())
            .map(|(name, v)| (name, max_abs(v)))
            .collect();
        println!(
            "residuals and products {:?}, asymmetry {:.3e}",
            out.residuals(),
            out.asymmetry()
        );
        for (name, v) in &largest {
            println!("{name}'s largest element {v:.3e}");
        }
        for (name, v) in largest {
            assert!(v > tau, "{name} is zero to the solve's tolerance: {v:e}");
        }
    }
    drop(plan);
    for file in FILES {
        assert!(first.join(file).is_file(), "{file} written");
    }
    let mut loading = ammonia(&[0], "[nevpt2_cubic_response]\nload = true\n");
    loading.output = None;
    loading.input = Some(first);
    loading.options_mut::<ScfStep>().load = true;
    loading.options_mut::<CasscfStep>().load = true;
    let plan = ran(loading).expect("the loading chain runs");
    assert!(held(&plan) == written, "the loaded step is the writer's");
}
