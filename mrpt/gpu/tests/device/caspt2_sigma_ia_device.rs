//! `fb_mrpt::caspt2::sigma_ia` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the couplings through f_ia, Si–Sijr, Sr–Srsi and Sir–Sijrs
//! both ways, at the oracle's seeded random cases of `tests/data/caspt2/`,
//! where f_ia is nonzero, on its seeded probes.
//!
//! Each check runs in three bases. At U = 1 the amplitudes are the raw
//! probe x_t and the oracle's `sigma_<P>_<Q>`, H0's block on it at P's
//! raw functions, is σ itself. In PC's bases each class's amplitudes are
//! the probe's projection on the kept range, `y_t = Uᵀ S x_t` over its own
//! U (`class_energy`'s) and S (`class_block`'s), and the oracle's in P's
//! basis `Uᵀ sigma`; Sijrs, which has no U, takes the probe itself. In the
//! ± bases a paired class (Sijr, Srsi, Sijrs) takes `paired`'s
//! coordinates, the probe's `z = Tᵀ G y` (G y its per-tuple covariant), σ
//! is fed `T z` and wrapped `Tᵀ σ`, and the oracle's is `Tᵀ Uᵀ sigma`.
//!
//! - **The blocks** (`each_pair_matches_the_oracle`): σ against that,
//!   within 1e-10 of the largest |σ|: one contraction in another order,
//!   and in the ± bases T's projection, `G T Tᵀ G = G` within 1e-12 over
//!   unit coordinates (`caspt2_classes_device.rs`), whose ε κ of the
//!   kept range's conditioning stays far under it at these cases.
//! - **The symmetry** (`each_pair_is_symmetric`): `⟨y_P, σ(y_Q)⟩` against
//!   `⟨y_Q, σ(y_P)⟩`, within 1e-12 of the larger of `‖y_P‖ ‖σ(y_Q)‖` and
//!   `‖y_Q‖ ‖σ(y_P)‖`, H0's symmetry: each side a sum of products of those
//!   norms' scale, reassociated.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::classes::{
    Paired, block_scratch, class_block, class_energy, class_scratch, paired,
};
use fb_mrpt::caspt2::sigma_ia::{sigma, sigma_scratch};
use fb_mrpt::class::{Batch, Class};

use crate::caspt2_fixture::{Case, OnCard, ledger, read, relabel};
use crate::nevpt2_reference::npy;

/// The cases where f_ia is nonzero.
const CASES: [&str; 2] = ["h2o_631g_cas22_random", "h2o_631g_cas44_random"];
/// The pairs, the smaller class first.
const PAIRS: [(Class, Class); 3] = [
    (Class::Si, Class::Sijr),
    (Class::Sr, Class::Srsi),
    (Class::Sir, Class::Sijrs),
];
/// σ against the oracle's, relative to the largest |σ|.
const BLOCK: f64 = 1e-10;
/// `⟨y_P, σ(y_Q)⟩` against `⟨y_Q, σ(y_P)⟩`, relative.
const SYMMETRY: f64 = 1e-12;

/// A class's basis size, its tuples and its oracle labels' shape.
fn shape(class: Class, case: &Case) -> (usize, usize, Vec<usize>) {
    let c = case.space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let labels = case.record["labels"][format!("{class:?}")]
        .as_array()
        .expect("labels")
        .iter()
        .map(|x| x.as_u64().expect("an extent") as usize)
        .collect();
    let tuples = match class {
        Class::Si => nc,
        Class::Sr => nv,
        Class::Sijr => nv * nc * nc,
        Class::Srsi => nv * nv * nc,
        Class::Sir => nv * nc,
        _ => nc * nv * nc * nv,
    };
    (basis(class, n), tuples, labels)
}

/// A class's basis size, Sijrs's 1.
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Si | Class::Sr => n.pow(3),
        Class::Sijr | Class::Srsi => n,
        Class::Sir => 2 * n * n,
        _ => 1,
    }
}

/// The oracle's array `name` of `class` (Fortran order over its labels)
/// at PC's tuples and basis, `[tuple][λ]` (the `sigma_ia` module's
/// layout over the raw functions).
fn at_pc(class: Class, case: &Case, name: &str) -> Vec<f64> {
    let data = npy(&case.dir, name);
    let (d, tuples, labels) = shape(class, case);
    let c = case.space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let mut out = vec![0.0; d * tuples];
    let count: usize = labels.iter().product();
    assert_eq!(data.len(), count, "{}: {name}'s labels", case.name);
    for flat in 0..count {
        // The oracle's labels, row-major, and their Fortran offset.
        let mut x = [0usize; 5];
        let (mut rest, mut fortran, mut stride) = (flat, 0, 1);
        for k in (0..labels.len()).rev() {
            x[k] = rest % labels[k];
            rest /= labels[k];
        }
        for k in 0..labels.len() {
            fortran += x[k] * stride;
            stride *= labels[k];
        }
        let (tuple, lambda) = match class {
            Class::Si | Class::Sr => (x[0], relabel(class, n, (x[1] * n + x[2]) * n + x[3])),
            // (i, j, r, t) → (r, j, i), t.
            Class::Sijr => ((x[2] * nc + x[1]) * nc + x[0], x[3]),
            // (r, s, i, t) → (r, s, i), t.
            Class::Srsi => ((x[0] * nv + x[1]) * nc + x[2], x[3]),
            // (i, r, k, t, u) → (r, i), (k, t, u).
            Class::Sir => (x[1] * nc + x[0], (x[2] * n + x[3]) * n + x[4]),
            // (i, j, r, s) → (i, r, j, s).
            _ => (((x[0] * nv + x[2]) * nc + x[1]) * nv + x[3], 0),
        };
        out[tuple * d + lambda] = data[fortran];
    }
    out
}

/// The basis a check runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Basis {
    /// U = 1, a struck function's column zero, the amplitudes the raw
    /// probe.
    Unit,
    /// PC's per-tuple U, `class_energy`'s.
    Pc,
    /// The paired classes' ± coordinates, `paired`'s, σ wrapped as
    /// `Tᵀ σ T`; the rest as `Pc`.
    Pm,
}

/// Every basis.
const EVERY: [Basis; 3] = [Basis::Unit, Basis::Pc, Basis::Pm];

/// Whether `class` takes ± coordinates.
fn pairs_up(class: Class) -> bool {
    matches!(class, Class::Sijr | Class::Srsi | Class::Sijrs)
}

/// A class's S (row-major; Sijrs's none), its U (`d × m` column-major) of
/// its own solve, and in `Basis::Pm` its ± coordinates.
fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    pm: bool,
) -> (Vec<f64>, Vec<f64>, Option<Paired>) {
    let c = inputs.space.counts;
    let on = gpu.stream();
    let d = basis(class, c.act);
    let s = if class == Class::Sijrs {
        Vec::new()
    } else {
        let mut s = budget.device::<f64>(0, d * d);
        let mut a = budget.device::<f64>(0, d * d);
        let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap());
        let mut host = Some(budget.pinned::<f64>(0, d * d));
        class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
        read(budget, on, &s)
    };
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (energy, pm) = if pm {
        let (energy, pm) = paired(
            gpu,
            class,
            inputs,
            Batch::Budget,
            0.0,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (energy, Some(pm))
    } else {
        let energy = class_energy(
            gpu,
            class,
            inputs,
            Batch::Budget,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (energy, None)
    };
    (s, energy.u, pm)
}

/// The per-tuple covariant `⟨Ω_t U|x⟩` of PC's coordinates `y` (`m` a
/// tuple) of a paired class, U orthonormal in S: Sijr's and Srsi's
/// `2 y_t − y_t′` (S_d = 2 S, S_x = −S), t′ the exchange partner;
/// Sijrs's raw `E_ri E_sj`, 4 a function and −2 its exchange.
fn tuple_covariant(class: Class, (nc, nv): (usize, usize), m: usize, y: &[f64]) -> Vec<f64> {
    let at = |i: usize, r: usize, j: usize, s: usize| ((i * nv + r) * nc + j) * nv + s;
    let partner = |t: usize| {
        if class == Class::Sijr {
            (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc
        } else {
            let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
            (s * nv + r) * nc + i
        }
    };
    (0..y.len())
        .map(|k| {
            if class == Class::Sijrs {
                let (i, r, j, s) = (
                    k / (nv * nc * nv),
                    (k / (nc * nv)) % nv,
                    (k / nv) % nc,
                    k % nv,
                );
                4.0 * (y[at(i, r, j, s)] + y[at(j, s, i, r)])
                    - 2.0 * (y[at(i, s, j, r)] + y[at(j, r, i, s)])
            } else {
                let (t, l) = (k / m, k % m);
                2.0 * y[k] - y[partner(t) * m + l]
            }
        })
        .collect()
}

/// One class in the test's hands: its U (`d × m` column-major; Sijrs's
/// one unread double), its modes, the per-tuple amplitudes `sigma` reads,
/// and in `Basis::Pm` a paired class's ± coordinates.
struct Side {
    class: Class,
    d: usize,
    m: usize,
    u: Vec<f64>,
    y: Vec<f64>,
    pm: Option<(Paired, Vec<f64>)>,
}

impl Side {
    fn new(
        budget: &Budget<'_>,
        gpu: &GpuResources,
        (class, basis_of): (Class, Basis),
        case: &Case,
        inputs: &Inputs<'_>,
    ) -> Self {
        let probe = at_pc(class, case, &format!("probe_{class:?}"));
        let c = case.space.counts;
        let d = basis(class, c.act);
        if basis_of == Basis::Unit || (class == Class::Sijrs && basis_of == Basis::Pc) {
            let kept = case.kept(class, d);
            let u = (0..d * d)
                .map(|k| if k % (d + 1) == 0 { kept[k / d] } else { 0.0 })
                .collect();
            return Self {
                class,
                d,
                m: d,
                u,
                y: probe,
                pm: None,
            };
        }
        let pm = basis_of == Basis::Pm && pairs_up(class);
        let (s, u, paired) = solved(budget, gpu, class, inputs, pm);
        let (u, m, y) = if class == Class::Sijrs {
            (vec![1.0], 1, probe)
        } else {
            let m = u.len() / d;
            let mut y = Vec::with_capacity(probe.len() / d * m);
            for x in probe.chunks(d) {
                let sx: Vec<f64> = (0..d)
                    .map(|p| (0..d).map(|q| s[p * d + q] * x[q]).sum())
                    .collect();
                y.extend((0..m).map(|k| (0..d).map(|p| u[p + d * k] * sx[p]).sum::<f64>()));
            }
            (u, m, y)
        };
        let Some(p) = paired else {
            return Self {
                class,
                d,
                m,
                u,
                y,
                pm: None,
            };
        };
        // The probe's ± coordinates, Tᵀ of its per-tuple covariant, and
        // the per-tuple amplitudes of that function, T z.
        let z = p.to_pm(&tuple_covariant(class, (c.core, c.virt), m, &y));
        let y = p.to_tuples([&z[0], &z[1]]);
        let z = [z[0].as_slice(), z[1].as_slice()].concat();
        Self {
            class,
            d,
            m,
            u,
            y,
            pm: Some((p, z)),
        }
    }

    /// The coordinates the check's dot products read: the ± ones, or the
    /// per-tuple ones.
    fn coordinates(&self) -> &[f64] {
        self.pm.as_ref().map_or(&self.y, |(_, z)| z)
    }

    /// A per-tuple covariant σ in this class's coordinates: `Tᵀ σ` for a
    /// paired class's ± ones.
    fn wrap(&self, sig: &[f64]) -> Vec<f64> {
        match &self.pm {
            Some((p, _)) => p.to_pm(sig).concat(),
            None => sig.to_vec(),
        }
    }

    /// The raw covariant `sig` (`[tuple][λ]`) in this class's coordinates.
    fn covariant(&self, sig: &[f64]) -> Vec<f64> {
        if self.class == Class::Sijrs {
            return self.wrap(sig);
        }
        let (d, m, u) = (self.d, self.m, &self.u);
        let tuples: Vec<f64> = sig
            .chunks(d)
            .flat_map(|x| (0..m).map(move |k| (0..d).map(|p| u[p + d * k] * x[p]).sum::<f64>()))
            .collect();
        self.wrap(&tuples)
    }
}

/// `data` uploaded, at least one double long.
// Stays: at least one double, where `testing::upload` gives an empty slice an empty buffer.
fn up(budget: &Budget<'_>, gpu: &GpuResources, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(gpu.stream().upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// σ of `from`'s amplitudes into `to`'s coordinates, by `sigma`, read
/// back and wrapped.
fn apply(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    from: &Side,
    to: &Side,
) -> Vec<f64> {
    let len = |s: &Side| {
        if s.class == Class::Sijrs {
            1
        } else {
            s.u.len()
        }
    };
    let (u_from, y_from, u_to) = (
        up(budget, gpu, &from.u),
        up(budget, gpu, &from.y),
        up(budget, gpu, &to.u),
    );
    let mut out = up(budget, gpu, &vec![0.0; to.y.len()]);
    let work = sigma_scratch(&inputs.space, from.class, to.class).unwrap();
    let mut work = budget.device::<f64>(0, work.max(1));
    sigma(
        gpu,
        inputs,
        (
            from.class,
            &part(&u_from, 0, len(from)),
            &part(&y_from, 0, from.y.len()),
        ),
        (
            to.class,
            &part(&u_to, 0, len(to)),
            &mut part_mut(&mut out, 0, to.y.len()),
        ),
        &mut work,
    )
    .unwrap_or_else(|e| panic!("{:?} → {:?}: {e}", from.class, to.class));
    to.wrap(&read(budget, gpu.stream(), &part(&out, 0, to.y.len())))
}

/// Each pair at each of `cases` in each of `bases`: the two sides, and σ
/// up (into the larger class) and down, in their coordinates.
fn each(
    cases: impl IntoIterator<Item = Case>,
    bases: &[Basis],
    mut check: impl FnMut(&Case, Basis, (&Side, &Side), (&[f64], &[f64])),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for &basis_of in bases {
            for (small, big) in PAIRS {
                let (q, p) = (
                    Side::new(&budget, &gpu, (small, basis_of), &case, &inputs),
                    Side::new(&budget, &gpu, (big, basis_of), &case, &inputs),
                );
                let upward = apply(&budget, &gpu, &inputs, &q, &p);
                let downward = apply(&budget, &gpu, &inputs, &p, &q);
                check(&case, basis_of, (&q, &p), (&upward, &downward));
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pair_matches_the_oracle() {
    pairs_match(CASES.map(Case::read), &EVERY);
}

/// Each f_ia pair both ways in each of `bases` at each of `cases` against
/// its oracle's σ.
pub(crate) fn pairs_match(cases: impl IntoIterator<Item = Case>, bases: &[Basis]) {
    each(
        cases,
        bases,
        |case, basis_of, (q, p), (upward, downward)| {
            for (from, to, got) in [(q, p, upward), (p, q, downward)] {
                let (f, t) = (from.class, to.class);
                let raw = at_pc(t, case, &format!("sigma_{t:?}_{f:?}"));
                let want = to.covariant(&raw);
                let scale = max_abs(&want);
                let miss = max_abs_diff(got, &want);
                assert!(scale > 0.0, "{}: {f:?} → {t:?}'s σ is zero", case.name);
                assert!(
                    miss <= BLOCK * scale,
                    "{} at {basis_of:?}: {f:?} → {t:?}'s σ off the oracle's by {miss:e} of {scale:e}",
                    case.name
                );
            }
        },
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pair_is_symmetric() {
    each(
        CASES.map(Case::read),
        &EVERY,
        |case, basis_of, (q, p), (upward, downward)| {
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
            let norm = |x: &[f64]| dot(x, x).sqrt();
            let (yp, yq) = (p.coordinates(), q.coordinates());
            let (a, b) = (dot(yp, upward), dot(yq, downward));
            let scale = (norm(yp) * norm(upward)).max(norm(yq) * norm(downward));
            let miss = (a - b).abs();
            assert!(
                miss <= SYMMETRY * scale,
                "{} at {basis_of:?}: ⟨y_{:?}, σ(y_{:?})⟩ = {a} off ⟨y_{:?}, σ(y_{:?})⟩ = {b} by {miss:e} \
             of {scale:e}",
                case.name,
                p.class,
                q.class,
                q.class,
                p.class
            );
        },
    );
}
