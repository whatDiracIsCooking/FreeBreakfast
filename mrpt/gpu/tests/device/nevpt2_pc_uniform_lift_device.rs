//! `fb_mrpt::nevpt2::pc_lift::class_uniform_lift`, PC's Schur lift over the
//! uniform space's stacked metric (`docs/nevpt2_hessian.md`, "PC";
//! `docs/nevpt2.md`, "The uniform perturber space"), on GPU 0 (tier 4), at
//! the `qd_nevpt2_uniform/` goldens' states: each `qd_nevpt2/` case's CI
//! (`ci.npy`), its pairs' dm1, dm2 and dm3 by `trans_rdm3` (within 1e-10 of
//! the committed ones, which checks the strings' order), its shared fields
//! and f3s `common::qd_point`'s. Every path turns the roots together,
//! `c_N(t) = e^{tK} c_N`, K the rotation in the plane of two seeded unit
//! vectors, so they stay orthonormal and ⟨M|M′⟩ does not move; the pairs'
//! RDM derivatives are `Γ(u_M, c_M′) + Γ(c_M, u_M′)` and `Γ(K u_M, c_M′) +
//! 2 Γ(u_M, u_M′) + Γ(c_M, K u_M′)`, `u_N = K c_N`. The cut is the
//! Hessian's floor, 1e-10. **The bars, by analysis, one run:**
//!
//! - **(a) The rise** (`the_null_block_rises_as_half_t_squared_l`), on
//!   `h2co_ccpvdz_sa2` (C2v) and `h6_631g_sa2`, the plane random in the
//!   determinants, which breaks the point's symmetry: per class whose
//!   largest lift ℓ is at least [`LIFTED`], the stacked metric's largest
//!   null-block eigenvalue over its largest, read at `c(±s)` with the cut
//!   at [`PROBE`] (so the lifted modes are among the dropped ones), by its
//!   second central difference at the three steps s = h, 2h and 4h, h
//!   where `½ h² ℓ` is 1e-2 of the gap to the first mode that is no null
//!   mode. At h it is ℓ within the stencil's truncation, c h² of a
//!   difference `ℓ + c h² + O(h⁴)`, bounded by the difference's own move
//!   from h to 2h, 3 c h², plus the eigensolve's rounding at the cut,
//!   `100 ε √(n d)` of σ_max on each of the four eigenvalues over h²,
//!   counted twice.
//! - **(b) The open shell's spin-null modes**
//!   (`the_doublets_spin_null_modes_do_not_lift`), on
//!   `h2o_skew_cation_sto3g_sa3`, three doublets, the plane spanned by
//!   `Σ x_pq E_pq c_0` and `Σ y_pq E_pq c_1`, x and y seeded symmetric:
//!   spin-free operators on the doublets, so the path stays a doublet's.
//!   The quintet modes of Sr and Si are null modes of the stacked metric
//!   ("Open shells"), the skew point has no other symmetry, and along the
//!   path every null mode's ℓ is under [`SPIN_NULL`], 1e-10 of σ_max, so
//!   t* is past [`LIFT_STEP`] and the lift's refusal (t* under 1e-3) does
//!   not fire.
//! - **At one root** (`at_one_root_it_is_class_lift`), on
//!   `h2co_ccpvdz_sa2`'s root 0 alone along (a)'s plane: the null count
//!   and ℓ are `class_lift`'s over the class walk's base at the floor
//!   within [`ONE_ROOT`], 1e-12 of the larger of ℓ and σ_max:
//!   the same S, S′ and S″ but S′'s and S″'s constants subtracted there and
//!   symmetrized here, and S⁺ by X here and by the walk's U there, each a
//!   rounding of L's terms.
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
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, syevd_lwork};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc_adjoint::{adjoint_scratch, class_energy_walk};
use fb_mrpt::nevpt2::pc_lift::{
    LIFT_STEP, Lift, class_lift, class_uniform_lift, lift_scratch, uniform_lift_scratch,
};
use fb_mrpt::nevpt2::sc::EnergyInputs;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd::direction;
use crate::common::qd_point::{OnCard, Point, case_dir, ledger, load, must};
use fb_core_gpu::testing::{download, upload};

/// The Hessian's conditioning floor (`[hessian] pc_floor`'s default).
const FLOOR: f64 = 1e-10;
/// The cut of the probes at `c(±s)`, relative.
const PROBE: f64 = 1e-6;
/// The least ℓ, of σ_max, (a) differences.
const LIFTED: f64 = 1e-8;
/// (b)'s bound on every null mode's ℓ, of σ_max.
const SPIN_NULL: f64 = 1e-10;
/// The one-root bar, relative.
const ONE_ROOT: f64 = 1e-12;
/// The rounding of a stacked eigenvalue, in `ε √(n d)` of σ_max: the cut's.
const NOISE: f64 = 100.0;
/// The plane's seeds.
const SEEDS: [u64; 2] = [48_740, 48_741];
/// The classes with a metric.
const CLASSES: [Class; 7] = [
    Class::Sr,
    Class::Si,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
];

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

/// The rotation of the plane of the orthonormal `e`: `e^{tK} c`, `K c` and
/// `K² c`, `K = e₀ e₁ᵀ − e₁ e₀ᵀ`.
struct Plane([Vec<f64>; 2]);

impl Plane {
    /// The plane of `a` and `b`, orthonormalized.
    fn of(a: &[f64], b: &[f64]) -> Plane {
        let e0: Vec<f64> = a.iter().map(|x| x / dot(a, a).sqrt()).collect();
        let off = axpy(b, -dot(&e0, b), &e0);
        let e1 = off.iter().map(|x| x / dot(&off, &off).sqrt()).collect();
        Plane([e0, e1])
    }

    fn k(&self, c: &[f64]) -> Vec<f64> {
        let [e0, e1] = &self.0;
        axpy(
            &e0.iter().map(|x| x * dot(e1, c)).collect::<Vec<_>>(),
            -dot(e0, c),
            e1,
        )
    }

    fn moved(&self, c: &[f64], t: f64) -> Vec<f64> {
        let k2 = self.k(&self.k(c));
        axpy(&axpy(c, t.sin(), &self.k(c)), 1.0 - t.cos(), &k2)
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

/// One case on the card: its counts, its point (its pairs' dm1, dm2 and
/// dm3 its CI's), the CI and its device strings' tables.
struct Case {
    counts: Counts,
    point: Point,
    ci: Ci,
}

impl Case {
    /// `name`'s, its CI's RDMs checked against the committed ones.
    fn load(
        budget: &Budget<'_>,
        gpu: &GpuResources,
        sets: Sets<'_, '_>,
        ci: Ci,
        name: &str,
    ) -> Case {
        let (counts, mut point) = load(name);
        let roots = ci.roots.len();
        assert_eq!(roots, point.n, "{name}'s roots");
        let dim = ci.alpha.count() * ci.beta.count();
        let mut work =
            budget.device::<f64>(0, rdm3_scratch_len(counts.act, dim, dim, Parity::None));
        for a in 0..roots {
            for b in 0..roots {
                let got = gamma(budget, gpu, sets, (&ci.roots[a], &ci.roots[b]), &mut work);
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
        Case { counts, point, ci }
    }
}

/// Every pair's RDMs at the roots `c`, or the path's derivatives at `c`
/// along `plane`, each `[pair][dm1, dm2, dm3]` on the card.
fn pair_rdms(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    (c, plane): (&[Vec<f64>], Option<&Plane>),
    work: &mut DeviceBuf<f64>,
) -> [Vec<[DeviceBuf<f64>; 3]>; 2] {
    let stream = gpu.stream();
    let roots = c.len();
    let mut out = [Vec::new(), Vec::new()];
    for a in 0..roots {
        for b in 0..roots {
            let mut g = |bra: &[f64], ket: &[f64]| gamma(budget, gpu, sets, (bra, ket), work);
            let (first, second) = match plane {
                None => (g(&c[a], &c[b]), [Vec::new(), Vec::new(), Vec::new()]),
                Some(plane) => {
                    let (ua, ub) = (plane.k(&c[a]), plane.k(&c[b]));
                    let (kua, kub) = (plane.k(&ua), plane.k(&ub));
                    let (uc, cu) = (g(&ua, &c[b]), g(&c[a], &ub));
                    let (kc, uu, ck) = (g(&kua, &c[b]), g(&ua, &ub), g(&c[a], &kub));
                    let first = [0, 1, 2].map(|k| axpy(&uc[k], 1.0, &cu[k]));
                    let second = [0, 1, 2].map(|k| axpy(&axpy(&kc[k], 1.0, &ck[k]), 2.0, &uu[k]));
                    (first, second)
                }
            };
            out[0].push(first.map(|x| upload(budget, 0, stream, &x).unwrap()));
            if plane.is_some() {
                out[1].push(second.map(|x| upload(budget, 0, stream, &x).unwrap()));
            }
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

/// `class_uniform_lift` of `pairs` along `path` at `floor`, over its own
/// scratch.
fn uniform(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (class, counts): (Class, &Counts),
    pairs: &[EnergyInputs<'_>],
    path: &[(EnergyInputs<'_>, EnergyInputs<'_>)],
    floor: f64,
) -> (Lift, Vec<f64>) {
    let roots = pairs.len().isqrt();
    let big = roots * basis(class, counts.act);
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = uniform_lift_scratch(class, counts, roots, lwork).unwrap();
    let mut scratch = budget.device::<f64>(0, dev);
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let path: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> =
        path.iter().map(|(a, b)| (a, b)).collect();
    class_uniform_lift(
        gpu,
        (class, counts),
        (&pairs, &path),
        floor,
        (&mut host, &mut host_info),
        &mut scratch,
        &mut info,
    )
    .unwrap()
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

/// What each probe needs: the case loaded, its strings on the card, and a
/// closure over them.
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
    let case = Case::load(&budget, &gpu, (&alpha, &beta), ci, name);
    f(&budget, &gpu, (&alpha, &beta), &case);
}

/// The plane of two seeded random unit vectors over `ci`'s determinants.
fn random_plane(ci: &Ci) -> Plane {
    let dim = ci.alpha.count() * ci.beta.count();
    Plane::of(&direction(SEEDS[0], dim), &direction(SEEDS[1], dim))
}

/// Every class's uniform lift of `case` along `plane` at `floor`, and the
/// pieces a probe moves: the base pairs and the path.
fn lifts(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: Sets<'_, '_>,
    case: &Case,
    plane: &Plane,
) -> Vec<(Class, Lift)> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, &case.counts, &case.point);
    let pairs = card.pairs(&case.point);
    let dim = case.ci.alpha.count() * case.ci.beta.count();
    let mut work =
        budget.device::<f64>(0, rdm3_scratch_len(case.counts.act, dim, dim, Parity::None));
    let [first, second] = pair_rdms(budget, gpu, sets, (&case.ci.roots, Some(plane)), &mut work);
    let path: Vec<_> = (0..pairs.len())
        .map(|p| (with(&pairs[p], &first[p]), with(&pairs[p], &second[p])))
        .collect();
    CLASSES
        .iter()
        .map(|&class| {
            (
                class,
                uniform(budget, gpu, (class, &case.counts), &pairs, &path, FLOOR).0,
            )
        })
        .collect()
}

/// Slow (`docs/testing.md`, "Slow cases"): a ladder of displaced metrics;
/// `at_one_root_it_is_class_lift` and
/// `the_doublets_spin_null_modes_do_not_lift` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_null_block_rises_as_half_t_squared_l() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let mut checked = 0;
    for name in ["h2co_ccpvdz_sa2", "h6_631g_sa2"] {
        with_case(name, |budget, gpu, sets, case| {
            let stream = gpu.stream();
            let plane = random_plane(&case.ci);
            let card = OnCard::new(budget, stream, &case.counts, &case.point);
            let pairs = card.pairs(&case.point);
            let dim = case.ci.alpha.count() * case.ci.beta.count();
            let mut work =
                budget.device::<f64>(0, rdm3_scratch_len(case.counts.act, dim, dim, Parity::None));
            let roots = &case.ci.roots;
            let [first, second] = pair_rdms(budget, gpu, sets, (roots, Some(&plane)), &mut work);
            let path: Vec<_> = (0..pairs.len())
                .map(|p| (with(&pairs[p], &first[p]), with(&pairs[p], &second[p])))
                .collect();
            for class in CLASSES {
                let counts = (class, &case.counts);
                let (lift, _) = uniform(budget, gpu, counts, &pairs, &path, FLOOR);
                println!(
                    "{name} {class:?}: {} null, ℓ {:.3e}, t* {:.3e}",
                    lift.null, lift.lift, lift.step
                );
                if lift.null == 0 || lift.lift < LIFTED {
                    continue;
                }
                // The null block's top at c(s) over its largest, the cut at
                // the probe's.
                let (_, base) = uniform(budget, gpu, counts, &pairs, &path, PROBE);
                let gap = base.get(lift.null).copied().unwrap_or(PROBE);
                let h = (2.0 * 1e-2 * gap / lift.lift).sqrt();
                let mut top = |s: f64| {
                    let c: Vec<Vec<f64>> = roots.iter().map(|c| plane.moved(c, s)).collect();
                    let [at, _] = pair_rdms(budget, gpu, sets, (&c, None), &mut work);
                    let moved: Vec<_> = (0..pairs.len()).map(|p| with(&pairs[p], &at[p])).collect();
                    let (_, dropped) = uniform(budget, gpu, counts, &moved, &path, PROBE);
                    dropped[lift.null - 1]
                };
                let zero = base[lift.null - 1];
                let mut rise = Vec::new();
                for s in [h, 2.0 * h, 4.0 * h] {
                    rise.push((top(s) + top(-s) - 2.0 * zero) / (s * s));
                }
                let d = (roots.len() * basis(class, case.counts.act)) as f64;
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
    assert!(checked > 0, "no class lifts along the random planes");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_spin_null_modes_do_not_lift() {
    let name = "h2o_skew_cation_sto3g_sa3";
    with_case(name, |budget, gpu, sets, case| {
        let n = case.counts.act;
        let roots = &case.ci.roots;
        let plane = Plane::of(
            &excited(&case.ci, &symmetric(n, SEEDS[0]), &roots[0]),
            &excited(&case.ci, &symmetric(n, SEEDS[1]), &roots[1]),
        );
        let got = lifts(budget, gpu, sets, case, &plane);
        let mut nulls = 0;
        for (class, lift) in got {
            println!(
                "{name} {class:?}: {} null, ℓ {:.3e}, t* {:.3e}",
                lift.null, lift.lift, lift.step
            );
            if matches!(class, Class::Sr | Class::Si) {
                nulls += lift.null;
            }
            assert!(
                lift.lift < SPIN_NULL && lift.step >= LIFT_STEP,
                "{name} {class:?}: a null mode lifts {:e} along a doublet path, t* {:e}",
                lift.lift,
                lift.step
            );
        }
        assert!(nulls > 0, "{name}: Sr and Si carry no null mode");
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the two lifts on one card and one fixture, then every comparison between them"
)]
fn at_one_root_it_is_class_lift() {
    let name = "h2co_ccpvdz_sa2";
    with_case(name, |budget, gpu, sets, case| {
        let stream = gpu.stream();
        let counts = &case.counts;
        let plane = random_plane(&case.ci);
        let card = OnCard::new(budget, stream, counts, &case.point);
        let own = card.inputs(&case.point, 0, 0);
        let dim = case.ci.alpha.count() * case.ci.beta.count();
        let mut work =
            budget.device::<f64>(0, rdm3_scratch_len(counts.act, dim, dim, Parity::None));
        let root = &case.ci.roots[..1];
        let [first, second] = pair_rdms(budget, gpu, sets, (root, Some(&plane)), &mut work);
        let path = [(with(&own, &first[0]), with(&own, &second[0]))];
        let (n, nc, nv) = (counts.act, counts.core, counts.virt);
        let n_mo = nc + n + nv;
        let dev = |len: usize| budget.device::<f64>(0, len.max(1));
        let mut bars: Vec<DeviceBuf<f64>> = [
            n * n,
            n.pow(4),
            nv * n,
            n * nc,
            nv * nc,
            n * n,
            n.pow(4),
            n.pow(6),
            n.pow(6),
            n.pow(6),
        ]
        .into_iter()
        .map(dev)
        .collect();
        let mut lambda = dev(counts.aux * n_mo * n_mo);
        for class in CLASSES {
            let lwork = syevd_lwork(1..=n.pow(3).max(2 * n * n), |k| gpu.syevd_lwork(k)).unwrap();
            let (ad, ap) = adjoint_scratch(class, counts, Batch::Width(0), lwork).unwrap();
            let (ld, lp) = lift_scratch(class, counts, lwork).unwrap();
            let mut scratch = dev(ad.max(ld));
            let mut info = budget.device::<i32>(0, 1);
            let mut host = Some(budget.pinned::<f64>(0, ap.max(lp).max(1)));
            let mut host_info = Some(budget.pinned::<i32>(0, 1));
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bars[..] else {
                unreachable!("ten bars")
            };
            let (mut e_core, mut e_virt) = (vec![0.0; nc], vec![0.0; nv]);
            let mut energy_bars = EnergyBars {
                h1e: part_mut(h1e, 0, h1e.len()),
                h2e: part_mut(h2e, 0, h2e.len()),
                h1e_v_sr: part_mut(sr, 0, sr.len()),
                h1e_v_si: part_mut(si, 0, si.len()),
                h1e_v_sir: part_mut(sir, 0, sir.len()),
                dm1: part_mut(dm1, 0, dm1.len()),
                dm2: part_mut(dm2, 0, dm2.len()),
                dm3: part_mut(dm3, 0, dm3.len()),
                f3ca: part_mut(f3ca, 0, f3ca.len()),
                f3ac: part_mut(f3ac, 0, f3ac.len()),
                e_core: &mut e_core,
                e_virt: &mut e_virt,
            };
            let len = lambda.len();
            let (_, base) = class_energy_walk(
                gpu,
                class,
                counts,
                &card.blocks,
                &own,
                (Batch::Width(0), FLOOR),
                None,
                &mut energy_bars,
                (&mut part_mut(&mut lambda, 0, len), 0),
                (None, true),
                (&mut host, &mut host_info),
                &mut scratch,
                &mut info,
            )
            .unwrap();
            let want = class_lift(
                gpu,
                class,
                counts,
                &own,
                (
                    (path[0].0.dm1, path[0].0.dm2, path[0].0.dm3),
                    (path[0].1.dm1, path[0].1.dm2, path[0].1.dm3),
                ),
                (&base, FLOOR),
                (&mut host, &mut host_info),
                &mut scratch,
                &mut info,
            )
            .unwrap();
            let (got, _) = uniform(budget, gpu, (class, counts), &[own], &path, FLOOR);
            let off = (got.lift - want.lift).abs();
            let scale = want.lift.abs().max(1.0);
            println!(
                "{class:?}: {} null, ℓ {:.6e} against class_lift's {:.6e} ({} null), off {:.1e}",
                got.null,
                got.lift,
                want.lift,
                want.null,
                off / scale
            );
            assert!(
                got.null == want.null && off <= ONE_ROOT * scale,
                "{class:?}: the uniform lift at one root, {got:?}, is not class_lift's {want:?}"
            );
        }
    });
}
