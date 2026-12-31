//! The CASPT2 Lagrangian's stationarity (tier 4;
//! `docs/caspt2_gradient.md`, "One root", "Frozen core" and "The bars"), at
//! `common::caspt2_point`'s one-root CASSCF, the skew water, CAS(4,4),
//! cc-pVDZ, all-electron and with the O 1s frozen.
//!
//! ```text
//! L = E_cas + E2 + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! With the multipliers held, L does not move along
//!
//! - **the orbitals**, C → C exp(t κ), κ a unit antisymmetric matrix over
//!   the pairs of one kind ([`KINDS`]): the CASSCF's non-redundant ones, the
//!   core–core (the frozen–correlated among them), the virtual–virtual and
//!   the active–active;
//! - **the CI**, c → (c + t d) / ‖c + t d‖, d a unit singlet orthogonal to
//!   c: E2 is smooth in c only among the unit vectors of its spin.
//!
//! **The reference holds no multiplier.** The generator below
//! (`writes_the_difference_references`) differences what L is made of along
//! each direction, E_cas, g_orb, g_ci and f whole and each E2, by the
//! forwards alone: `caspt2::adjoint::energy`, `fock::build` and the sigma.
//! The test contracts them with the multipliers the library solves in the
//! run, so a fault in either half of the adjoint moves the sum.
//!
//! **The bar** is 1e-7 of the source's norm, the Z-vector's 1e-10 through
//! the difference. The source is b_o alone, `[h, h̄] + Σ_L [B^L, Λ^L]` on
//! the host from the run's own h̄ and Λ: it leaves out b_c, so the bar is
//! under the page's. The guard is E_cas and E2 at the point, each within
//! 1e-9 hartree of the stored ones, both stationary in what the solves
//! leave.
//!
//! **The step** is h = 2⁻¹². E_cas and E2 are rounded to about 1e-14 of the
//! 76 hartree, so a difference to about 1.5 · 1e-12 / h = 6e-9 at worst. A
//! normalized function turns with c over √σ, σ its metric's eigenvalue, so
//! the truncation goes as (h / √σ)⁴; the generator asserts that no stencil
//! gains or loses a mode.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::caspt2_point::{Adjoint, Ask, Method, ONE_ROOT, On, Point, run};
use common::nevpt2_water::{CasTerms, QdMoved, SaPoint, Shared};
use common::{fd, rotated, singlet};
use fb_ci::rdm::Parity;
use fb_core::error_handling::Result;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::adjoint::{Ends, Point as At, energy};
use fb_mrpt::caspt2::lagrangian::RESPONSE;
use fb_mrpt::caspt2::{Shift, Space};

use crate::caspt2_lagrangian_device::{Left, OneRoot};
use crate::common;

const TEST: &str = "caspt2_lagrangian_stationarity_device";
/// The step and the directions' seeds: the orbitals' κ, then the CI's d.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [72_600, 72_601],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// E_cas and E2 at the point against the stored ones, hartree.
const GUARD: f64 = 1e-9;

/// The kinds of pair a κ is over, in the directions' order; the CI's
/// follows.
const KINDS: [&str; 4] = [
    "the non-redundant pairs",
    "the core–core pairs",
    "the virtual–virtual pairs",
    "the active–active pairs",
];

/// Each E2 the reference holds: its key and its frozen core orbitals.
const ENERGIES: [(&str, usize); 2] = [("all_electron", 0), ("frozen_core", 1)];
/// The key of E_cas, g_orb, g_ci and f, which no E2 moves.
const CAS: &str = "casscf";

/// E2 unshifted, `frozen` core orbitals frozen.
fn unshifted(frozen: usize) -> OneRoot {
    OneRoot {
        frozen,
        shift: Shift::None,
    }
}

/// 1 where `c`'s largest component is positive, else −1: g_ci, z and the
/// path along d are odd in c, whose sign is the solve's.
fn orientation(c: &[f64]) -> f64 {
    let largest = c.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()));
    largest.expect("a determinant").signum()
}

/// Which of [`KINDS`] the pair `p > q` is of.
fn kind(space: &Space, p: usize, q: usize) -> usize {
    let (core, occupied) = (space.counts.core, space.counts.core + space.counts.act);
    match (p, q) {
        _ if p < core => 1,
        _ if q >= occupied => 2,
        _ if q >= core && p < occupied => 3,
        _ => 0,
    }
}

/// [`KINDS`]' κ, each `n_mo²` column-major and unit, over one seeded matrix.
fn turns(space: &Space) -> [Vec<f64>; 4] {
    let m = space.n_mo();
    let v = fd::direction(TAKEN.directions[0], m * m);
    [0, 1, 2, 3].map(|of| {
        let mut k = vec![0.0; m * m];
        for q in 0..m {
            for p in (q + 1..m).filter(|&p| kind(space, p, q) == of) {
                k[p + m * q] = v[p + m * q];
                k[q + m * p] = -v[p + m * q];
            }
        }
        normalized(&k)
    })
}

fn inner(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn normalized(x: &[f64]) -> Vec<f64> {
    let norm = inner(x, x).sqrt();
    x.iter().map(|x| x / norm).collect()
}

/// f's lower triangle, by columns.
fn lower(f: &[f64], m: usize) -> impl Iterator<Item = f64> + '_ {
    (0..m).flat_map(move |q| (q..m).map(move |p| f[p + m * q]))
}

/// What L is made of at a point: the CASSCF's `[E_cas, g_orb.., g_ci..,
/// f's lower triangle..]` and each of [`ENERGIES`], with its solve's length.
#[derive(Default)]
struct Parts {
    cas: Vec<f64>,
    e2: Vec<f64>,
    modes: Vec<usize>,
}

/// The generator's method: L's parts at the point and at ∓2h, ∓h, h and 2h
/// along each direction.
struct Differences;

/// [`energy`]'s arrays and ends, and the CASSCF's at a moved point.
struct Forwards {
    moved: QdMoved,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl Forwards {
    /// L's parts at the orbitals and the unit CI vector `at`.
    fn parts(
        &mut self,
        on: &On<'_, Differences>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        at: [&[f64]; 2],
    ) -> Result<Parts> {
        let s = on.shared;
        let CasTerms {
            energies,
            gradient,
            fock,
            sigma,
        } = (self.moved).cas_terms(s, on.manager, held, p, b_rows, at)?;
        let e = energies[0];
        let g_ci = sigma.iter().zip(at[1]).map(|(h, c)| 2.0 * (h - e * c));
        let mut parts = Parts {
            cas: std::iter::once(e)
                .chain(gradient)
                .chain(g_ci)
                .chain(lower(&fock, s.water.n_mo))
                .collect(),
            ..Parts::default()
        };
        let [h, b, vectors] = self.moved.uploaded();
        let point = At {
            h: part(h, 0, h.len()),
            b: part(b, 0, b.len()),
            vectors: part(vectors, 0, vectors.len()),
            parity: Parity::None,
            alpha: p.sets.0,
            beta: p.sets.1,
        };
        for (_, frozen) in ENERGIES {
            let ends = Ends {
                host: &mut self.host,
                host_info: &mut self.host_info,
                scratch: &mut self.scratch,
                info: &mut self.info,
            };
            let f = unshifted(frozen).functional(s);
            let (solution, _) = energy(held.gpu(0), &f, &point, &RESPONSE, &mut self.arrays, ends)?;
            parts.e2.push(solution.e2);
            parts.modes.push(solution.amplitudes.len());
        }
        Ok(parts)
    }
}

impl Method for Differences {
    type Tenants = Forwards;
    /// The parts at the point, then along each direction.
    type Report = (Parts, Vec<[Parts; 4]>);

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        _: &mut Layout,
        _: &mut Layout,
    ) -> Result<Forwards> {
        let (mut arrays, mut device, mut pinned) = (0, 0, 0);
        for (_, frozen) in ENERGIES {
            let f = unshifted(frozen).functional(s);
            let (d, p) = f.energy_scratch(s.dim(), s.dim(), |k| s.lwork(k))?;
            arrays = arrays.max(f.arrays_len());
            (device, pinned) = (device.max(d), pinned.max(p));
        }
        Ok(Forwards {
            moved: QdMoved::new(s, budget, 1, 0.0)?,
            arrays: budget.device(0, arrays),
            scratch: budget.device(0, device),
            info: budget.device(0, 1),
            host: Some(budget.pinned(0, pinned)),
            host_info: Some(budget.pinned(0, 1)),
        })
    }

    fn body(
        forwards: &mut Forwards,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        _: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Self::Report)> {
        let s = on.shared;
        let (n, m) = (s.dims.n_ao, s.water.n_mo);
        let (b_rows, _) = on.manager.b_whole()?;
        let c0 = p.host_c.to_vec();
        let root = common::pass::download_part(held, p.staging, &p.roots, s.dim())?;
        let sign = orientation(&root);
        let root: Vec<f64> = root.iter().map(|c| sign * c).collect();
        let d = singlet(
            &s.alpha,
            &s.beta,
            &fd::direction(TAKEN.directions[1], s.dim()),
        );
        let along = inner(&d, &root);
        let d: Vec<f64> = d.iter().zip(&root).map(|(d, c)| d - along * c).collect();
        let d = normalized(&d);

        let steps = [-2.0, -1.0, 1.0, 2.0].map(|k| k * TAKEN.h);
        let base = forwards.parts(on, held, p, &b_rows, [&c0, &root])?;
        let mut stencils = Vec::new();
        for kappa in turns(&unshifted(0).functional(s).space) {
            let mut stencil: [Parts; 4] = Default::default();
            for (into, t) in stencil.iter_mut().zip(steps) {
                let c = rotated(&c0, n, m, &kappa, t);
                *into = forwards.parts(on, held, p, &b_rows, [&c, &root])?;
            }
            stencils.push(stencil);
        }
        let mut stencil: [Parts; 4] = Default::default();
        for (into, t) in stencil.iter_mut().zip(steps) {
            let v: Vec<f64> = root.iter().zip(&d).map(|(c, d)| c + t * d).collect();
            *into = forwards.parts(on, held, p, &b_rows, [&c0, &normalized(&v)])?;
        }
        stencils.push(stencil);
        Ok((Vec::new(), (base, stencils)))
    }
}

/// ‖b_o‖ over `pairs` from the functional's h̄ and Λ, z^c's share in them:
/// `T − Tᵀ`, `T_qp = Σ_r h_rq (h̄ + h̄ᵀ)_rp` and as much of each B^L and Λ^L.
fn source_norm(point: &Point, pairs: &Pairs, adjoint: &Adjoint) -> f64 {
    let (m, aux) = (point.space.n_mo(), point.space.counts.aux);
    let mut t = vec![0.0; m * m];
    let mut add = |x: &[f64], bar: &[f64], width: usize| {
        let at = |r: usize, p: usize| (r * m + p) * width..(r * m + p + 1) * width;
        for q in 0..m {
            for p in 0..m {
                t[q * m + p] += (0..m)
                    .map(|r| {
                        inner(&x[at(r, q)], &bar[at(r, p)]) + inner(&x[at(r, q)], &bar[at(p, r)])
                    })
                    .sum::<f64>();
            }
        }
    };
    add(&point.h, &adjoint.h_bar, 1);
    add(&point.b, &adjoint.lambda, aux);
    let of_pairs = (0..m).flat_map(|q| (q + 1..m).map(move |p| (p, q)));
    of_pairs
        .filter(|&(p, q)| pairs.position(p, q).is_some())
        .map(|(p, q)| (t[q * m + p] - t[p * m + q]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The derivative of L with `ENERGIES[energy]`'s E2 along every direction,
/// at the multipliers [`OneRoot`] leaves.
fn is_stationary(energy: usize) {
    let (key, frozen) = ENERGIES[energy];
    let started = std::time::Instant::now();
    let (_, left) = run(&ONE_ROOT, unshifted(frozen));
    let point = Point::of(&ONE_ROOT);
    let Left {
        lagrangian,
        adjoint,
        inactive,
        root,
    } = &left;
    let (m, nc, na) = (
        point.space.n_mo(),
        point.space.counts.core,
        point.space.counts.act,
    );
    let (cas, e2) = (fd::read(TEST, &TAKEN, CAS), fd::read(TEST, &TAKEN, key));
    let moved = fd::guard(TEST, &cas, &point.energies, GUARD).max(fd::guard(
        TEST,
        &e2,
        &[lagrangian.solution.e2],
        GUARD,
    ));
    let pairs = Pairs::new(m, nc, na).unwrap();
    let norm = source_norm(point, &pairs, adjoint);
    println!(
        "{key}: E_cas and E2 moved by {moved:.1e} since the reference; ‖b_o‖ {norm:.3e}, {:.2} s",
        started.elapsed().as_secs_f64()
    );

    // ⟨z^c, f⟩ over f's lower triangle.
    let sign = orientation(root);
    let z_c: Vec<f64> = adjoint.z_c.iter().map(|z| sign * z).collect();
    let above = transposed(inactive, m);
    let folded = lower(inactive, m).zip(lower(&above, m));
    let on_diagonal = (0..m).flat_map(|q| (q..m).map(move |p| p == q));
    let z_f: Vec<f64> = folded
        .zip(on_diagonal)
        .map(|((below, above), diagonal)| if diagonal { below } else { below + above })
        .collect();

    let bar = STATIONARY * norm;
    let names = KINDS.into_iter().chain(["the CI"]);
    assert_eq!(cas.difference.len(), KINDS.len() + 1, "a difference each");
    for (name, (of_cas, of_e2)) in names.zip(cas.difference.iter().zip(&e2.difference)) {
        let (e_cas, rest) = of_cas.split_at(1);
        let (g_orb, rest) = rest.split_at(pairs.count());
        let (g_ci, f) = rest.split_at(z_c.len());
        assert_eq!(f.len(), z_f.len(), "f's lower triangle");
        let terms = [
            e_cas[0],
            of_e2[0],
            inner(&adjoint.z_o, g_orb),
            inner(&z_c, g_ci),
            inner(&z_f, f),
        ];
        let moves: f64 = terms.iter().sum();
        println!("{key}: dL along {name} {moves:.2e} (bar {bar:.2e}); terms {terms:?}");
        assert!(
            moves.abs() <= bar,
            "{key}: L moves along {name} by {moves:e}, past {bar:e}: {terms:?}"
        );
    }
}

fn transposed(x: &[f64], m: usize) -> Vec<f64> {
    (0..m * m).map(|at| x[at / m + m * (at % m)]).collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_all_electron_lagrangian_is_stationary_along_every_direction() {
    is_stationary(0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_frozen_core_lagrangian_is_stationary_along_every_direction() {
    is_stationary(1);
}

/// The generator: the five-point differences of L's parts along each
/// direction, and E_cas and each E2 at the point, the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (_, (base, stencils)) = run(&ONE_ROOT, Differences);
    for (of, parts) in stencils.iter().enumerate() {
        for parts in parts {
            assert_eq!(
                parts.modes, base.modes,
                "direction {of} gains or loses a mode"
            );
        }
    }
    let difference = |of: &dyn Fn(&Parts) -> Vec<f64>| -> Vec<Vec<f64>> {
        let along = |e: &[Parts; 4]| {
            FIRST_5.accumulate(TAKEN.h, |k| match k {
                -2 => of(&e[0]),
                -1 => of(&e[1]),
                1 => of(&e[2]),
                _ => of(&e[3]),
            })
        };
        stencils.iter().map(along).collect()
    };
    let mut cases = BTreeMap::from([(
        CAS.to_owned(),
        fd::Case {
            value: vec![base.cas[0]],
            difference: difference(&|p| p.cas.clone()),
        },
    )]);
    for (at, (key, _)) in ENERGIES.into_iter().enumerate() {
        let case = fd::Case {
            value: vec![base.e2[at]],
            difference: difference(&|p| vec![p.e2[at]]),
        };
        cases.insert(key.to_owned(), case);
    }
    fd::write(TEST, &TAKEN, &cases);
}
