//! The stretched water dimer the screen's cases share
//! (`gradient_device.rs`, `hessian_device.rs`): its geometry, a run of it
//! at the default `[eri]` and `[scf]` but for what a case sets, and the
//! run quantities their bars read: the dropped columns' bound, the energy's
//! and the Fock matrix's sensitivity to a dropped column, C's norms, the
//! CPHF's U, the molecule's extent and the convergence error a final
//! commutator leaves.

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals::df_eri::{EriDims, pair_columns};
use fb_steps::Scf;
use fb_steps::{
    EriStep, Gradient, GradientTable, Hessian, HessianResponseStep, HessianTable, ScfStep, run,
};
use serde_json::{Value, json};
use std::marker::PhantomData;

/// The tight commutator.
pub const TIGHT_COMMUTATOR: f64 = 1e-10;

/// The largest reduced exponent `ab / (a + b)` of the most diffuse
/// primitives of two cc-pVDZ shells that can fall under the screen, 1/bohr²:
/// every contracted shell of H and O carries a diffuse primitive but the
/// polarization ones, H's p at 0.727 and O's d at 1.185, whose own pair is
/// 0.59; taken at 0.6.
pub const REDUCED_EXPONENT: f64 = 0.6;

/// The case `name` of fb-integrals-host's `tests/data/gradient.json`'s `df_rhf`.
fn case(name: &str) -> Value {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(super::data(
            "../../../integrals/host/tests/data/gradient.json",
        ))
        .unwrap(),
    )
    .unwrap();
    json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// A stretched water dimer in cc-pVDZ / cc-pVDZ-JKFIT, bohr: the PySCF
/// water beside the distorted water moved by (1.3, 5.2, 7.6), its O 9.3
/// bohr and its nearest H 8.6 bohr from the first molecule's atoms, so the
/// default screen drops the polarization pairs across the gap.
pub fn stretched_dimer() -> Value {
    let a = case("h2o_ccpvdz");
    let b = case("h2o_distorted_ccpvdz");
    let shift = [1.3, 5.2, 7.6];
    let mut atoms = a["atoms"].as_array().unwrap().clone();
    for atom in b["atoms"].as_array().unwrap() {
        let mut atom = atom.clone();
        for (k, s) in shift.iter().enumerate() {
            atom["coord"][k] = (atom["coord"][k].as_f64().unwrap() + s).into();
        }
        atoms.push(atom);
    }
    json!({
        "name": "water_dimer_stretched",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "atoms": atoms,
    })
}

/// The dimer's gradient at the default `[eri]` and `[scf]` but for an
/// explicit `schwarz` threshold and the tight commutator when `tight`: its
/// total, the pairs the build dropped and their bound
/// (`EriManager::dropped_bound`), the SCF's final commutator and its
/// energy; B (`n_aux` rows of `n_col`), each of its columns' AO pair and
/// weight ([`pair_columns`]), D, and C's occupied and virtual blocks'
/// spectral norms, bounded; and, from a Hessian run (its CPHF at
/// [`super::TIGHT_CPHF`], which the bars carry through U), U's largest
/// column and the Hessian.
pub struct AtDefaults {
    pub total: Vec<f64>,
    pub dropped: usize,
    pub dropped_bound: f64,
    pub residual: f64,
    pub energy: f64,
    pub b: Vec<f64>,
    pub columns: Vec<(usize, usize, f64)>,
    pub d: Vec<f64>,
    /// `‖C_o‖₂ ‖C_v‖₂`, each `‖C_p‖₂² = λ_max(C_pᵀ C_p)` at most its
    /// largest absolute row sum (Gershgorin).
    pub c_norms: f64,
    /// The largest Frobenius norm over the coordinates x of the CPHF's
    /// `U^x` (`HessianResponseOutput::u`), the run a Hessian; 0 otherwise.
    pub u: f64,
    /// The Hessian, `3 n_atom` square (`HessianOutput::total`), and its
    /// five terms by name, the run a Hessian; empty otherwise.
    pub hessian: Vec<f64>,
    pub terms: Vec<(&'static str, Vec<f64>)>,
    /// U whole, `n_vir n_occ` rows a coordinate, and each coordinate's
    /// true CPHF residual (`HessianResponseOutput::residuals`), the run a
    /// Hessian; empty otherwise.
    pub u_all: Vec<f64>,
    pub cphf_residuals: Vec<f64>,
    /// The orbital energies, C (`n_ao` rows, column-major) and the
    /// occupied count.
    pub epsilon: Vec<f64>,
    pub c: Vec<f64>,
    pub n_occ: usize,
}

/// [`AtDefaults`] of the stretched dimer, run, a Hessian when `hessian`
/// (its gradient the same step's) and a gradient otherwise: run once a
/// test binary for each set of arguments and shared by the cases that ask
/// for it, so a binary whose cases compare against the same run pays for
/// it once (#2830).
pub fn at_defaults(schwarz: Option<f64>, tight: bool, hessian: bool) -> &'static AtDefaults {
    type Runs = Vec<((Option<u64>, bool, bool), &'static AtDefaults)>;
    static RUNS: std::sync::Mutex<Runs> = std::sync::Mutex::new(Vec::new());
    let key = (schwarz.map(f64::to_bits), tight, hessian);
    let mut runs = RUNS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, found)) = runs.iter().find(|(k, _)| *k == key) {
        return found;
    }
    let found: &'static AtDefaults = Box::leak(Box::new(run_at_defaults(schwarz, tight, hessian)));
    runs.push((key, found));
    found
}

/// [`at_defaults`]' run.
fn run_at_defaults(schwarz: Option<f64>, tight: bool, hessian: bool) -> AtDefaults {
    // FULL CHAIN: the screen and the SCF's tolerances are what these cases
    // compare, so each run converges its own SCF under them.
    let mut config = super::reference_config(&stretched_dimer(), "dimer_");
    let table = if hessian { "hessian" } else { "gradient" };
    config.set_table(table, "").unwrap();
    *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
    if hessian {
        *config.options_mut::<fb_steps::Hessian<fb_steps::Scf>>() = HessianTable {
            terms: true,
            ..HessianTable::default()
        };
        config
            .options_mut::<fb_steps::HessianResponseStep>()
            .tolerance = Some(super::TIGHT_CPHF);
    }
    let eri = config.options_mut::<EriStep>();
    if let Some(t) = schwarz {
        eri.schwarz_threshold = t;
    }
    if tight {
        let scf = config.options_mut::<ScfStep>();
        scf.max_iterations = 200;
        scf.energy_tolerance = 1e-12;
        scf.commutator_tolerance = TIGHT_COMMUTATOR;
    }
    let run = run(config, Backing::Real).expect("the dimer's calculation runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let n_occ = run.plan.bus().shared().dims.n_beta;
    let total = run
        .plan
        .output(Gradient::<Scf>(PhantomData))
        .total()
        .to_vec();
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    let eri = run.plan.output(EriStep);
    let eri = eri.fitted().unwrap();
    let shared = run.plan.bus().shared();
    let dims = EriDims::count(&shared.basis, shared.aux.as_ref());
    let mut columns = vec![(0, 0, 0.0); eri.n_col()];
    pair_columns(&dims, &shared.basis, |c, m, n, w| {
        columns[c] = (m as usize, n as usize, w);
    });
    let c = scf.c();
    let n = scf.epsilon().len();
    let gershgorin = |cols: std::ops::Range<usize>| -> f64 {
        cols.clone()
            .map(|p| {
                cols.clone()
                    .map(|q| {
                        (0..n)
                            .map(|k| c[k + n * p] * c[k + n * q])
                            .sum::<f64>()
                            .abs()
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    };
    let c_norms = (gershgorin(0..n_occ) * gershgorin(n_occ..n)).sqrt();
    let (mut u, mut h, mut terms, mut u_all, mut cphf_residuals) =
        (0.0, Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if hessian {
        let response = run.plan.output(HessianResponseStep);
        let rows = (n - n_occ) * n_occ;
        u = response
            .u()
            .chunks(rows)
            .map(|x| x.iter().map(|v| v * v).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
        u_all = response.u().to_vec();
        cphf_residuals = response.residuals().to_vec();
        let out = run.plan.output(Hessian::<Scf>(PhantomData));
        h = out.total().to_vec();
        assert!(h.iter().all(|h| h.is_finite()), "{h:?}");
        terms = out.terms().map(|(name, t)| (name, t.to_vec())).collect();
    }
    AtDefaults {
        total,
        dropped: eri.dropped_pairs(),
        dropped_bound: eri.dropped_bound(),
        residual: scf.residual(),
        energy: scf.energy(),
        b: eri.b_whole().expect("B is read back").0,
        columns,
        d: scf.d().to_vec(),
        c_norms,
        u,
        hessian: h,
        terms,
        u_all,
        cphf_residuals,
        epsilon: scf.epsilon().to_vec(),
        c: c.to_vec(),
        n_occ,
    }
}

/// The largest sensitivities, over the columns of B the screen zeroes, of
/// the energy and of the Fock matrix to a column, at the unscreened run's
/// B and D (`none`), each per unit 2-norm of the column, hartree; the
/// zeroed columns are those all zero in `screened`'s B and not in `none`'s.
///
/// Every zeroed column is an off-diagonal pair's, weight 2: with `B_Q` row
/// `Q` of B as a symmetric square matrix (each column at `(m, n)` and
/// `(n, m)`), zeroing column `b` moves each `B_Q` by `-b_Q E`,
/// `E = e_m e_nᵀ + e_n e_mᵀ`. In `E = ½ Σ γ_Q² - ¼ Σ tr(B_Q D B_Q D)`,
/// `γ_Q = tr(B_Q D)`, the energy's derivative in the column is
/// `2 γ_Q D_mn - (D B_Q D)_mn`, whose 2-norm over Q is the first, read
/// whole. In `F = h + J - ½ K`, `J = Σ B_Q γ_Q` moves by
/// `-E (b · γ) - 2 D_mn Σ b_Q B_Q`, at most `‖b‖ (√2 ‖γ‖ + 2 |D_mn| ‖B‖_F)`
/// in the Frobenius norm, `‖B‖_F² = Σ_Q ‖B_Q‖_F²`; and `K = Σ B_Q D B_Q`
/// by `-Σ b_Q (E D B_Q + B_Q D E)`, each `‖E D B_Q‖_F` at most the 2-norms
/// of rows m and n of `D B_Q`, so `½ K` by at most `‖b‖ (R_m + R_n)`,
/// `R_m² = Σ_Q ‖(D B_Q)_{m,:}‖²`: the second, their sum.
pub fn column_sensitivities(none: &AtDefaults, screened: &AtDefaults) -> (f64, f64) {
    let n_col = none.columns.len();
    let n_aux = none.b.len() / n_col;
    let n = (none.d.len() as f64).sqrt().round() as usize;
    assert_eq!(n * n, none.d.len());
    let zero = |b: &[f64], c: usize| (0..n_aux).all(|q| b[q * n_col + c] == 0.0);
    let zeroed: Vec<usize> = (0..n_col)
        .filter(|&c| zero(&screened.b, c) && !zero(&none.b, c))
        .collect();
    assert!(!zeroed.is_empty(), "the screen zeroes a column");
    let d = |i: usize, j: usize| none.d[i + n * j];
    // Each B_Q square, γ, ‖B‖_F and, for each zeroed column's m and n,
    // D B_Q's rows.
    let mut b_q = vec![0.0; n * n];
    let mut gamma = vec![0.0; n_aux];
    let mut b_f2 = 0.0;
    let mut rows = vec![0.0; n_aux * n * n];
    for q in 0..n_aux {
        b_q.fill(0.0);
        for (c, &(m, k, w)) in none.columns.iter().enumerate() {
            let v = none.b[q * n_col + c];
            b_q[m + n * k] = v;
            b_q[k + n * m] = v;
            gamma[q] += w * v * d(m, k);
        }
        b_f2 += b_q.iter().map(|v| v * v).sum::<f64>();
        // D B_Q, row-major: rows[q][i][l].
        for i in 0..n {
            for l in 0..n {
                rows[(q * n + i) * n + l] = (0..n).map(|k| d(i, k) * b_q[k + n * l]).sum();
            }
        }
    }
    let gamma_norm = gamma.iter().map(|g| g * g).sum::<f64>().sqrt();
    let r = |i: usize| -> f64 {
        (0..n_aux)
            .map(|q| {
                (0..n)
                    .map(|l| rows[(q * n + i) * n + l].powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            .sqrt()
    };
    let (mut energy, mut fock) = (0.0_f64, 0.0_f64);
    for &c in &zeroed {
        let (m, k, w) = none.columns[c];
        assert_eq!(w, 2.0, "a zeroed column is an off-diagonal pair's");
        let de: f64 = (0..n_aux)
            .map(|q| {
                let dbd: f64 = (0..n).map(|l| rows[(q * n + m) * n + l] * d(l, k)).sum();
                (2.0 * gamma[q] * d(m, k) - dbd).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        energy = energy.max(de);
        fock = fock.max(
            std::f64::consts::SQRT_2 * gamma_norm + 2.0 * d(m, k).abs() * b_f2.sqrt() + r(m) + r(k),
        );
    }
    (energy, fock)
}

/// The stretched dimer's largest distance between two of its atoms, bohr:
/// the farthest a shell pair's centres lie apart.
pub fn largest_distance() -> f64 {
    let atoms = stretched_dimer()["atoms"].as_array().unwrap().clone();
    let at = |a: &Value| -> Vec<f64> { (0..3).map(|k| a["coord"][k].as_f64().unwrap()).collect() };
    let mut r = 0.0_f64;
    for a in &atoms {
        for b in &atoms {
            let (a, b) = (at(a), at(b));
            r = r.max((0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt());
        }
    }
    r
}

/// The convergence error of a gradient whose SCF stopped at a commutator
/// `r = ‖Xᵀ(FDS - SDF)X‖_F`, per component, hartree/bohr, `u` the largest
/// `‖U^x‖_F` ([`AtDefaults::u`]). The analytic formula omits the orbital
/// response, so it moves at first order in the orbitals' distance κ from
/// the stationary point, `δg_x = (∂²E/∂x∂κ) · κ`. The energy's orbital
/// gradient is `w = 4 F_ov`, in the MO basis, its Hessian `4 M` (M the
/// CPHF's, `docs/hessian.md`, "The equations"), so `κ = (4 M)⁻¹ w`;
/// and `∂²E/∂x∂κ = -4 B^x = -4 M U^x`. M symmetric, `δg_x = -U^x · w`,
/// with no gap and no derivative scale: at most `‖U^x‖_F ‖w‖_F`, and
/// `r = 2√2 ‖F_ov‖_F`, so `‖w‖_F = √2 r`: `√2 u r`.
pub fn convergence_error(r: f64, u: f64) -> f64 {
    std::f64::consts::SQRT_2 * u * r
}

/// Bounds on the CPHF's M of `run`, a Hessian's (`docs/hessian.md`, "The
/// equations"), built whole on the host from its B, C and ε: a floor under
/// its smallest eigenvalue, certified by a Cholesky factorization of
/// `M − τ I` at the floor τ, the largest of a bisection's that factors; and
/// a ceiling over its largest, its largest absolute row sum (Gershgorin).
///
/// In the MO basis, `b_Q = Cᵀ B_Q C`, the product `(M U)_ai = (ε_a − ε_i)
/// U_ai + [C_vᵀ G(D_U) C_o]_ai`, `D_U = 2 (X + Xᵀ)`, `X = C_v U C_oᵀ`,
/// `G = J − ½ K`, is `M_ai,bj = (ε_a − ε_i) δ + Σ_Q (4 b_ai b_bj − b_ab b_ij
/// − b_aj b_bi)`, at row `a + n_vir i`, U's.
pub fn orbital_hessian_bounds(run: &AtDefaults) -> (f64, f64) {
    let n_col = run.columns.len();
    let n_aux = run.b.len() / n_col;
    let n = run.epsilon.len();
    assert_eq!(run.c.len(), n * n, "as many orbitals as AOs");
    let (o, v) = (run.n_occ, n - run.n_occ);
    // b_Q = Cᵀ B_Q C, each n × n row-major, by B_Q C then Cᵀ (B_Q C).
    let mut b_mo = vec![0.0; n_aux * n * n];
    let mut b_q = vec![0.0; n * n];
    let mut bc = vec![0.0; n * n];
    for q in 0..n_aux {
        b_q.fill(0.0);
        for (col, &(m, k, _)) in run.columns.iter().enumerate() {
            let x = run.b[q * n_col + col];
            b_q[m * n + k] = x;
            b_q[k * n + m] = x;
        }
        for m in 0..n {
            for p in 0..n {
                bc[m * n + p] = (0..n).map(|k| b_q[m * n + k] * run.c[k + n * p]).sum();
            }
        }
        let out = &mut b_mo[q * n * n..(q + 1) * n * n];
        for p in 0..n {
            for r in 0..n {
                out[p * n + r] = (0..n).map(|m| run.c[m + n * p] * bc[m * n + r]).sum();
            }
        }
    }
    let at = |q: usize, p: usize, r: usize| b_mo[(q * n + p) * n + r];
    let dim = v * o;
    let mut m_ = vec![0.0; dim * dim];
    for i in 0..o {
        for a in 0..v {
            let row = a + v * i;
            for j in 0..o {
                for b in 0..v {
                    let mut s = 0.0;
                    for q in 0..n_aux {
                        s += 4.0 * at(q, o + a, i) * at(q, o + b, j)
                            - at(q, o + a, o + b) * at(q, i, j)
                            - at(q, o + a, j) * at(q, o + b, i);
                    }
                    if (a, i) == (b, j) {
                        s += run.epsilon[o + a] - run.epsilon[i];
                    }
                    m_[row * dim + b + v * j] = s;
                }
            }
        }
    }
    let ceiling = (0..dim)
        .map(|r| {
            m_[r * dim..(r + 1) * dim]
                .iter()
                .map(|x| x.abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    // Whether M − τ I factors: positive definite, λ_min > τ.
    let factors = |tau: f64| -> bool {
        let mut l = m_.clone();
        for r in 0..dim {
            l[r * dim + r] -= tau;
        }
        for j in 0..dim {
            let d = l[j * dim + j] - (0..j).map(|k| l[j * dim + k].powi(2)).sum::<f64>();
            if d <= 0.0 {
                return false;
            }
            let d = d.sqrt();
            l[j * dim + j] = d;
            for r in j + 1..dim {
                let s: f64 = (0..j).map(|k| l[r * dim + k] * l[j * dim + k]).sum();
                l[r * dim + j] = (l[r * dim + j] - s) / d;
            }
        }
        true
    };
    // λ_min is at most the smallest diagonal element; bisect under it.
    let (mut lo, mut hi) = (
        0.0,
        (0..dim)
            .map(|r| m_[r * dim + r])
            .fold(f64::INFINITY, f64::min),
    );
    assert!(factors(lo), "M is positive definite: the SCF is a minimum");
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if factors(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, ceiling)
}
