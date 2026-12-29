//! `fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_lifts`, the
//! uniform space's Schur lift on every model state (`docs/nevpt2_hessian.md`,
//! "PC"; `docs/nevpt2.md`, "The uniform perturber space"), on GPU 0 (tier
//! 4), at the `qd_nevpt2_uniform/` goldens' states `h8_sto3g_sa3_polished`
//! (three roots, CAS(4,4)) and `h2o_skew_cation_sto3g_sa3` (the open-shell
//! cation SA-3): each case's CI (`ci.npy`), its pairs' dm1, dm2 and dm3 by
//! `trans_rdm3` (within 1e-10 of the committed ones, which checks the
//! strings' order), its shared fields and f3s `common::qd_point`'s. A
//! direction is a raw ċ_r = ξ_r + Σ_s c_s θ_sr, ξ_r off the roots and θ
//! antisymmetric, so Cᵀ Ċ is antisymmetric, u = ċ, and the QD builders'
//! tangent, each pair's `Γ(ċ_M, c_N) + Γ(c_M, ċ_N)`, is the path's first
//! derivative; its unit norm over the root set. The path c_r(t) = e^{tK}
//! c_r is K's Taylor series on the host, K = Σ_r (ξ_r c_rᵀ − c_r ξ_rᵀ) +
//! C θ Cᵀ. The floor is the Hessian's, 1e-10. **The bars, by analysis, one
//! run:**
//!
//! - **(a) The rise** (`the_null_block_rises_as_half_t_squared_l`), ξ_r
//!   seeded random in the determinants, which breaks the point's symmetry
//!   and, at the cation, its spin: per class whose ℓ is at least
//!   [`LIFTED`], the stacked metric built by the forward at c(±s), cut at
//!   [`PROBE`] (so the lifted modes are among the dropped ones), its
//!   null block's largest eigenvalue over its largest by the second central
//!   difference at s = h, 2h and 4h, h where `½ h² ℓ` is 1e-2 of the gap
//!   to the first mode that is no null mode. At h it is ℓ within the
//!   stencil's truncation, c h² of a difference `ℓ + c h² + O(h⁴)`, bounded
//!   by the difference's own move from h to 2h, 3 c h², plus the
//!   eigensolve's rounding at the cut, `100 ε √(n d)` of σ_max on each of
//!   the four eigenvalues over h², counted twice. Neither
//!   case refuses: the call returns its lifts, t* per class.
//! - **(b) The open shell's spin-null modes**
//!   (`the_cations_quintet_modes_do_not_lift_along_its_spin`), ξ_r the
//!   part off the roots of `Σ x_pq E_pq c_r`, x seeded symmetric per root:
//!   spin-free operators on the doublets, so the path stays a doublet's.
//!   The quintet modes of Sr and Si are null modes of the stacked metric
//!   ("Open shells"), the skew point has no other symmetry, and every null
//!   mode's ℓ is under [`SPIN_NULL`], 1e-10 of σ_max, so t* is past
//!   [`LIFT_STEP`].
//! - **A direction that does not move the root set**, ċ = C s with s
//!   symmetric, has u at round-off: every class is no lift.
//!
//! **Backend independence.** The directions are host-seeded and built on
//! the host, their RDMs by `trans_rdm3`; a lift is an eigenvalue of L,
//! invariant to the gauge of V_n and of S⁺'s factor. Nothing committed is
//! read past the inputs.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, syevd_lwork};
use fb_mrpt::class::Class;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc_lift::{LIFT_STEP, Lift, class_uniform_lift, uniform_lift_scratch};
use fb_mrpt::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_uniform_lifts, pc_effective_hamiltonian_uniform_lifts_scratch,
};
use fb_mrpt::nevpt2::sc::EnergyInputs;

use crate::common::fd::direction;
use crate::common::qd_point::{OnCard, Point, case_dir, ledger, load, must};
use fb_core_gpu::testing::{download, upload};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The open-shell cation SA-3.
const CATION: &str = "h2o_skew_cation_sto3g_sa3";
/// The Hessian's conditioning floor (`[hessian] pc_floor`'s default).
const FLOOR: f64 = 1e-10;
/// The cut of the probes at `c(±s)`, relative.
const PROBE: f64 = 1e-6;
/// The least ℓ, of σ_max, (a) differences.
const LIFTED: f64 = 1e-8;
/// (b)'s bound on every null mode's ℓ, of σ_max.
const SPIN_NULL: f64 = 1e-10;
/// The rounding of a stacked eigenvalue, in `ε √(n d)` of σ_max: the cut's.
const NOISE: f64 = 100.0;
/// The directions' seed.
const SEED: u64 = 5296;

/// A case's CI: its strings and its roots.
struct Ci {
    alpha: StringSet,
    beta: StringSet,
    roots: Vec<Vec<f64>>,
}

/// The CI of `name`, from `qd_nevpt2.json` or its open-shell manifest.
fn load_ci(name: &str) -> Ci {
    let dir = case_dir(name);
    let case = ["qd_nevpt2.json", "qd_nevpt2_open_shell.json"]
        .iter()
        .find_map(|file| {
            let text = std::fs::read_to_string(dir.join("..").join(file)).unwrap();
            let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
            doc["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == name)
                .cloned()
        })
        .unwrap_or_else(|| panic!("{name} is in no manifest"));
    let n = case["ncas"].as_u64().unwrap() as usize;
    let (na, nb) = match case["nelecas_alpha_beta"].as_array() {
        Some(ab) => (
            ab[0].as_u64().unwrap() as usize,
            ab[1].as_u64().unwrap() as usize,
        ),
        None => {
            let ne = case["nelecas"].as_u64().unwrap() as usize;
            (ne - ne / 2, ne / 2)
        }
    };
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let (shape, ci) = must(&dir, "ci");
    let dim = shape[1] * shape[2];
    assert_eq!(dim, alpha.count() * beta.count(), "{name}'s determinants");
    let roots = (0..shape[0])
        .map(|r| ci[r * dim..(r + 1) * dim].to_vec())
        .collect();
    Ci { alpha, beta, roots }
}

type Sets<'s, 'a> = (&'s DeviceStringSet<'a>, &'s DeviceStringSet<'a>);

/// Γ(bra, ket)'s dm1, dm2 and dm3 by `trans_rdm3`, on the host.
fn gamma(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    (bra, ket): (&[f64], &[f64]),
    work: &mut DeviceBuf<f64>,
) -> [Vec<f64>; 3] {
    let stream = gpu.stream();
    let n = sets.0.n_orbitals();
    let (b, k) = (
        upload(budget, 0, stream, bra).unwrap(),
        upload(budget, 0, stream, ket).unwrap(),
    );
    let mut out = [n.pow(2), n.pow(4), n.pow(6)].map(|len| budget.device::<f64>(0, len));
    let [dm1, dm2, dm3] = &mut out;
    trans_rdm3(
        gpu,
        sets,
        (&part(&b, 0, bra.len()), &part(&k, 0, ket.len())),
        (Parity::None, Parity::None),
        (dm1, dm2, dm3),
        work,
    )
    .unwrap();
    out.map(|o| download(budget, 0, stream, &part(&o, 0, o.len())).unwrap())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `a + t b`.
fn axpy(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

/// A direction of the root set: the roots `c`, the parts off them `xi`
/// and the in-span rotation `theta` (`n × n` row-major, antisymmetric).
struct Path {
    c: Vec<Vec<f64>>,
    xi: Vec<Vec<f64>>,
    theta: Vec<f64>,
}

impl Path {
    /// The path of `raw`'s parts off the roots `c` and a seeded θ, scaled
    /// to unit norm over the root set.
    fn of(c: &[Vec<f64>], raw: &[Vec<f64>], seed: u64) -> Path {
        let n = c.len();
        let mut xi: Vec<Vec<f64>> = raw
            .iter()
            .map(|r| c.iter().fold(r.clone(), |x, cs| axpy(&x, -dot(cs, &x), cs)))
            .collect();
        let t = direction(seed, n * n);
        let mut theta: Vec<f64> = (0..n * n).map(|k| t[k] - t[(k % n) * n + k / n]).collect();
        let norm = (xi.iter().map(|x| dot(x, x)).sum::<f64>()
            + theta.iter().map(|x| x * x).sum::<f64>())
        .sqrt();
        for x in &mut xi {
            x.iter_mut().for_each(|v| *v /= norm);
        }
        theta.iter_mut().for_each(|v| *v /= norm);
        Path {
            c: c.to_vec(),
            xi,
            theta,
        }
    }

    /// K x.
    fn k(&self, x: &[f64]) -> Vec<f64> {
        let n = self.c.len();
        let mut out = vec![0.0; x.len()];
        for r in 0..n {
            let (cx, xx) = (dot(&self.c[r], x), dot(&self.xi[r], x));
            out = axpy(&axpy(&out, cx, &self.xi[r]), -xx, &self.c[r]);
            let mixed: f64 = (0..n)
                .map(|s| self.theta[r * n + s] * dot(&self.c[s], x))
                .sum();
            out = axpy(&out, mixed, &self.c[r]);
        }
        out
    }

    /// ċ_r = K c_r.
    fn dot_c(&self) -> Vec<Vec<f64>> {
        self.c.iter().map(|c| self.k(c)).collect()
    }

    /// e^{tK} c_r, K's Taylor series to rounding.
    fn moved(&self, t: f64) -> Vec<Vec<f64>> {
        self.c
            .iter()
            .map(|c| {
                let (mut sum, mut term) = (c.clone(), c.clone());
                for j in 1..200 {
                    term = self.k(&term).iter().map(|x| x * t / j as f64).collect();
                    sum = axpy(&sum, 1.0, &term);
                    if dot(&term, &term).sqrt() < 1e-18 {
                        break;
                    }
                }
                sum
            })
            .collect()
    }
}

/// `Σ_pq x_pq E_pq c` over the strings' replacement lists, `x` row-major
/// `n × n`, `E_pq` the sum of its two spins'.
fn excited(ci: &Ci, x: &[f64], c: &[f64]) -> Vec<f64> {
    let (n, nb) = (ci.alpha.n_orbitals(), ci.beta.count());
    let mut out = vec![0.0; c.len()];
    for ia in 0..ci.alpha.count() {
        for ib in 0..nb {
            let value = c[ia * nb + ib];
            for r in ci.alpha.replacements(ia) {
                let to = r.target as usize * nb + ib;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
            for r in ci.beta.replacements(ib) {
                let to = ia * nb + r.target as usize;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
        }
    }
    out
}

/// The `n × n` seeded symmetric matrix, row-major.
fn symmetric(n: usize, seed: u64) -> Vec<f64> {
    let r = direction(seed, n * n);
    (0..n * n)
        .map(|at| r[at] + r[(at % n) * n + at / n])
        .collect()
}

/// `class`'s basis size `d` over `n` active orbitals (`fb_mrpt::nevpt2::pc`'s).
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sr | Class::Si => n.pow(3),
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    }
}

/// One case on the card: its counts, its point (its pairs' dm1, dm2 and
/// dm3 its CI's) and the CI.
struct Case {
    counts: Counts,
    point: Point,
    ci: Ci,
}

impl Case {
    fn dim(&self) -> usize {
        self.ci.alpha.count() * self.ci.beta.count()
    }

    fn work(&self, budget: &Budget<'_>) -> DeviceBuf<f64> {
        let dim = self.dim();
        budget.device::<f64>(0, rdm3_scratch_len(self.counts.act, dim, dim, Parity::None))
    }
}

/// `name` loaded, its strings on the card, and `f` over them; its CI's
/// RDMs checked against the committed ones.
fn with_case(name: &str, f: impl FnOnce(&Budget<'_>, &GpuResources, Sets<'_, '_>, &Case)) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let ci = load_ci(name);
    let tables = crate::common::qd_point::ledger();
    let mut at = Layout::new();
    let span_a = at.span(DeviceStringSet::staging_len(&ci.alpha));
    let span_b = at.span(DeviceStringSet::staging_len(&ci.beta));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let stream = gpu.stream();
    let mut alpha = DeviceStringSet::new(lease.device(0, span_a), &ci.alpha);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&ci.alpha));
    drop(
        alpha
            .upload(stream, &ci.alpha, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let mut beta = DeviceStringSet::new(lease.device(0, span_b), &ci.beta);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&ci.beta));
    drop(
        beta.upload(stream, &ci.beta, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let sets = (&alpha, &beta);
    let (counts, mut point) = load(name);
    let roots = ci.roots.len();
    assert_eq!(roots, point.n, "{name}'s roots");
    let dim = ci.alpha.count() * ci.beta.count();
    let mut work = budget.device::<f64>(0, rdm3_scratch_len(counts.act, dim, dim, Parity::None));
    for a in 0..roots {
        for b in 0..roots {
            let got = gamma(&budget, &gpu, sets, (&ci.roots[a], &ci.roots[b]), &mut work);
            for (k, rdm) in got.into_iter().enumerate() {
                let at = point.rdm(a, b, k);
                let off = (rdm.iter().zip(&point.fields[at]))
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(
                    off <= 1e-10,
                    "{name} ({a}, {b}) RDM {k}: {off:e} off the golden"
                );
                point.fields[at] = rdm;
            }
        }
    }
    let case = Case { counts, point, ci };
    f(&budget, &gpu, sets, &case);
}

/// Every pair's dm1, dm2 and dm3 at the roots `c`, or with `dot` the QD
/// builders' tangent `Γ(ċ_M, c_N) + Γ(c_M, ċ_N)`, each on the card.
fn pair_rdms(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    (c, dot): (&[Vec<f64>], Option<&[Vec<f64>]>),
    work: &mut DeviceBuf<f64>,
) -> Vec<[DeviceBuf<f64>; 3]> {
    let stream = gpu.stream();
    let n = c.len();
    let mut out = Vec::new();
    for a in 0..n {
        for b in 0..n {
            let got = match dot {
                None => gamma(budget, gpu, sets, (&c[a], &c[b]), work),
                Some(d) => {
                    let uc = gamma(budget, gpu, sets, (&d[a], &c[b]), work);
                    let cu = gamma(budget, gpu, sets, (&c[a], &d[b]), work);
                    [0, 1, 2].map(|k| axpy(&uc[k], 1.0, &cu[k]))
                }
            };
            out.push(got.map(|x| upload(budget, 0, stream, &x).unwrap()));
        }
    }
    out
}

/// `base` with its dm1, dm2 and dm3 `rdms`'.
fn with<'a>(base: &EnergyInputs<'a>, rdms: &'a [DeviceBuf<f64>; 3]) -> EnergyInputs<'a> {
    EnergyInputs {
        dm1: part(&rdms[0], 0, base.dm1.len()),
        dm2: part(&rdms[1], 0, base.dm2.len()),
        dm3: part(&rdms[2], 0, base.dm3.len()),
        ..*base
    }
}

/// The lifts of `case` along each of `dots`, each a root set's raw ċ.
fn lifts(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    case: &Case,
    dots: &[Vec<Vec<f64>>],
) -> Vec<[Lift; 8]> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, &case.counts, &case.point);
    let pairs = card.pairs(&case.point);
    let (n, dim) = (case.ci.roots.len(), case.dim());
    let mut work = case.work(budget);
    let flat = |c: &[Vec<f64>]| upload(budget, 0, stream, &c.concat()).unwrap();
    let roots = flat(&case.ci.roots);
    let tangents: Vec<Vec<[DeviceBuf<f64>; 3]>> = dots
        .iter()
        .map(|d| pair_rdms(budget, gpu, sets, (&case.ci.roots, Some(d)), &mut work))
        .collect();
    let entries: Vec<Vec<EnergyInputs<'_>>> = tangents
        .iter()
        .map(|t| (0..n * n).map(|p| with(&pairs[p], &t[p])).collect())
        .collect();
    let raw: Vec<DeviceBuf<f64>> = dots.iter().map(|d| flat(d)).collect();
    let directions: Vec<(&[EnergyInputs<'_>], _)> = entries
        .iter()
        .zip(&raw)
        .map(|(e, r)| (&e[..], part(r, 0, n * dim)))
        .collect();
    let big = n * case.counts.act.pow(3).max(2 * case.counts.act.pow(2));
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) =
        pc_effective_hamiltonian_uniform_lifts_scratch(&case.counts, dim, n, lwork).unwrap();
    let mut scratch = budget.device::<f64>(0, dev);
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    pc_effective_hamiltonian_uniform_lifts(
        gpu,
        (&case.counts, sets),
        &pairs,
        FLOOR,
        part(&roots, 0, n * dim),
        &directions,
        (&mut host, &mut host_info),
        (&mut scratch, &mut info),
    )
    .unwrap()
}

/// `class_uniform_lift`'s dropped eigenvalues over the largest of the
/// stacked metric at the roots `c`, cut at `cut`.
fn dropped(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    (case, class): (&Case, Class),
    c: &[Vec<f64>],
    cut: f64,
) -> Vec<f64> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, &case.counts, &case.point);
    let base = card.pairs(&case.point);
    let mut work = case.work(budget);
    let at = pair_rdms(budget, gpu, sets, (c, None), &mut work);
    let pairs: Vec<EnergyInputs<'_>> = (0..base.len()).map(|p| with(&base[p], &at[p])).collect();
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let path: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> = refs.iter().map(|&p| (p, p)).collect();
    let big = c.len() * basis(class, case.counts.act);
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = uniform_lift_scratch(class, &case.counts, c.len(), lwork).unwrap();
    let mut scratch = budget.device::<f64>(0, dev);
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    class_uniform_lift(
        gpu,
        (class, &case.counts),
        (&refs, &path),
        cut,
        (&mut host, &mut host_info),
        &mut scratch,
        &mut info,
    )
    .unwrap()
    .1
}

/// Slow: `the_cations_quintet_modes_do_not_lift_along_its_spin` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_null_block_rises_as_half_t_squared_l() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let mut checked = 0;
    for name in [CASE, CATION] {
        with_case(name, |budget, gpu, sets, case| {
            let (n, dim) = (case.ci.roots.len(), case.dim());
            let raw: Vec<Vec<f64>> = (0..n).map(|r| direction(SEED + r as u64, dim)).collect();
            let path = Path::of(&case.ci.roots, &raw, SEED + 100);
            // ċ = C s, s symmetric: the root set does not move.
            let s = symmetric(n, SEED + 200);
            let still: Vec<Vec<f64>> = (0..n)
                .map(|r| {
                    (0..n).fold(vec![0.0; dim], |x, q| {
                        axpy(&x, s[q * n + r], &case.ci.roots[q])
                    })
                })
                .collect();
            let got = lifts(budget, gpu, sets, case, &[path.dot_c(), still]);
            assert!(
                got[1].iter().all(|l| l.null == 0 && l.lift == 0.0),
                "{name}: a direction that does not move the roots lifts {:?}",
                got[1]
            );
            for (x, &class) in Class::ALL.iter().enumerate() {
                let lift = got[0][x];
                println!(
                    "{name} {class:?}: {} null, ℓ {:.3e}, t* {:.3e}",
                    lift.null, lift.lift, lift.step
                );
                if lift.null == 0 || lift.lift < LIFTED {
                    continue;
                }
                let at = (case, class);
                let base = dropped(budget, gpu, sets, at, &case.ci.roots, PROBE);
                let gap = base.get(lift.null).copied().unwrap_or(PROBE);
                let h = (2.0 * 1e-2 * gap / lift.lift).sqrt();
                let top =
                    |s: f64| dropped(budget, gpu, sets, at, &path.moved(s), PROBE)[lift.null - 1];
                let zero = base[lift.null - 1];
                let rise: Vec<f64> = [h, 2.0 * h, 4.0 * h]
                    .into_iter()
                    .map(|s| (top(s) + top(-s) - 2.0 * zero) / (s * s))
                    .collect();
                let d = (n * basis(class, case.counts.act)) as f64;
                let rounding = 4.0 * NOISE * f64::EPSILON * d.sqrt() / (h * h);
                let bar = (rise[1] - rise[0]).abs() + 2.0 * rounding;
                let off = (rise[0] - lift.lift).abs();
                println!(
                    "{name} {class:?}: h {h:.3e}, the rise {rise:?} against ℓ {:.6e}, off \
                     {off:.1e} under {bar:.1e}",
                    lift.lift
                );
                assert!(
                    off <= bar && bar <= 1e-2 * lift.lift,
                    "{name} {class:?}: the null block rises {} at h {h:e}, ℓ {}: {off:e} off, \
                     the bar {bar:e}",
                    rise[0],
                    lift.lift
                );
                checked += 1;
            }
        });
    }
    assert!(checked > 0, "no class lifts along the random directions");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cations_quintet_modes_do_not_lift_along_its_spin() {
    with_case(CATION, |budget, gpu, sets, case| {
        let (n, act) = (case.ci.roots.len(), case.counts.act);
        let raw: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                let x = symmetric(act, SEED + 300 + r as u64);
                excited(&case.ci, &x, &case.ci.roots[r])
            })
            .collect();
        let path = Path::of(&case.ci.roots, &raw, SEED + 400);
        let got = lifts(budget, gpu, sets, case, &[path.dot_c()]);
        let mut nulls = 0;
        for (x, &class) in Class::ALL.iter().enumerate() {
            let lift = got[0][x];
            println!(
                "{CATION} {class:?}: {} null, ℓ {:.3e}, t* {:.3e}",
                lift.null, lift.lift, lift.step
            );
            if matches!(class, Class::Sr | Class::Si) {
                nulls += lift.null;
            }
            assert!(
                lift.lift < SPIN_NULL && lift.step >= LIFT_STEP,
                "{CATION} {class:?}: a null mode lifts {:e} along a doublet path, t* {:e}",
                lift.lift,
                lift.step
            );
        }
        assert!(nulls > 0, "{CATION}: Sr and Si carry no null mode");
    });
}
