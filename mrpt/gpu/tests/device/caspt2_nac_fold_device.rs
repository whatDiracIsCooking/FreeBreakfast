//! The XMS-CASPT2 coupling d_PQ folded into one solve
//! (`fb_mrpt::caspt2::nac`'s "The fold") and its pieces apart, on GPU 0
//! (tier 4; `docs/caspt2_gradient.md`, "The coupling", "The bars"), at
//! `common::caspt2_point`'s SA-3 CASSCFs of equal weights and the skew
//! H₂CO's of (0.5, 0.3, 0.2), the real shift 0.2, each through its
//! derivative passes, to the bars that need no reference.
//!
//! - **The fold is the sum**: its one solve and one pass are h_PQ over
//!   E_Q − E_P, d^CAS, d^XMS and d^PT2 from a solve and a pass each, within
//!   1e-8 bohr⁻¹.
//! - **Antisymmetric**: d^CAS, d^XMS, d^PT2 and both totals at (Q, P) are
//!   minus those at (P, Q), and h_QP is h_PQ, within 1e-10 of the piece's
//!   norm, every solve at a tenth of [`TOLERANCE`].
//! - **Two CASSCF roots within 1e-8**, at equal weights: the fold given
//!   energies of the roots 5e-9 hartree apart is the fold at their own
//!   within the same 1e-8, where a term over that gap would be 1e8 of T, and
//!   d^CAS alone is refused naming the roots. The point's orbitals, roots
//!   and H_eff are the converged ones, so it shows that the coupling's path
//!   reads no gap, not how the CASSCF or its Hessian fare at such a point.
//! - **At U = 1 d^CAS's T is the pair's own**: the combination at
//!   [`over_roots`] of it is the one at ½ (e_P e_Qᵀ − e_Q e_Pᵀ), within
//!   1e-12.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::caspt2_point::{
    Adjoint, Ask, DOUBLET, EQUAL, Method, On, Reference, SHIFT, UNEQUAL, run,
};
use common::nevpt2_water::{SaPoint, Shape as _, Shared, TOLERANCE};
use common::pass::download_part;
use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_ci::rdm::Parity;
use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::nac::{combine, csf_term};
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::caspt2::adjoint::{Functional, XmsEnergy};
use fb_mrpt::caspt2::lagrangian::{self, Given, Multistate, RESPONSE, TransitionDensity};
use fb_mrpt::caspt2::nac::{Folded, Rotation, over_roots, pair, root_gap};
use fb_mrpt::caspt2::{Shift, Space, effective_hamiltonian};
use fb_mrpt::coupling::Pair;
use fb_mrpt::lagrangian::{Adjoints, Point as At, Response, Solved};

use crate::caspt2_sigma_ta_device::norm;
use crate::common;
use crate::nevpt2_nac_antisymmetry_device::matrices;

/// The fold against the sum of the pieces, bohr⁻¹.
const SUM: f64 = 1e-8;
/// A piece at (Q, P) against (P, Q), of its norm.
const ANTISYMMETRIC: f64 = 1e-10;
/// d^CAS at U = 1 against the pair's own T, bohr⁻¹.
const IDENTITY: f64 = 1e-12;
/// The roots' spacing where they all but meet, hartree.
const CLOSE: f64 = 5e-9;
/// The pieces, in [`Coupling::pieces`]' order.
const NAMES: [&str; 4] = ["h_PQ", "d^CAS", "d^XMS", "d^PT2"];

/// The pairs, each five adjoints, h_PQ, d^CAS, d^XMS, d^PT2 and the fold; and
/// whether the first is then folded at close roots too and its d^CAS taken
/// at U = 1.
struct Couplings {
    pairs: &'static [(usize, usize)],
    close: bool,
}

struct Laid {
    spans: Option<(lagrangian::Spans, fb_mcscf::nac::Spans)>,
    /// h̄, Λ and X.
    sums: [DeviceBuf<f64>; 3],
    /// The active space's h_eff, eri, ppaa and papa.
    integrals: [DeviceBuf<f64>; 4],
    /// D^X, a basis motion, Z and z.
    out: [DeviceBuf<f64>; 4],
}

/// What a pair's adjoints leave beside their passes.
struct Left {
    ediff: f64,
    /// The CSF terms of d^CAS, d^PT2 and the fold.
    csf: [Vec<f64>; 3],
}

struct Report {
    /// One a pair; of a run that asks for it, then the fold's at close roots
    /// and d^CAS's two at U = 1.
    left: Vec<Left>,
    /// d^CAS's refusal at close roots.
    refused: Option<(ErrorKind, String)>,
}

/// A pair's couplings through their passes.
struct Coupling {
    /// h_PQ, then d^CAS, d^XMS and d^PT2, their CSF terms in them.
    pieces: [Vec<f64>; 4],
    /// The pieces' total, and the fold's.
    total: Vec<f64>,
    folded: Vec<f64>,
}

/// A Lagrangian on the multistate tenants.
#[derive(Clone, Copy)]
enum Of<'r> {
    /// h_PQ.
    Numerator,
    /// d^XMS.
    Rotation,
    /// The fold, at the combination's right-hand side.
    Folded(&'r [f64]),
}

/// What every solve at the point reads.
struct Solving<'a, 'v, 'h> {
    on: &'a On<'v, Couplings>,
    held: &'a mut Held<'h>,
    given: &'a Given<'a>,
    energy: &'a XmsEnergy,
    sums: &'a mut [DeviceBuf<f64>; 3],
    integrals: &'a mut [DeviceBuf<f64>; 4],
    out: &'a mut [DeviceBuf<f64>; 4],
    e_core: f64,
}

impl Method for Couplings {
    type Tenants = Laid;
    type Report = Report;

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Laid> {
        let counts = s.functional().counts;
        let f = Functional {
            space: Space { counts, frozen: 0 },
            shift: Shift::Real(SHIFT),
        };
        let n = s.extra.reference.weights.len();
        let shape = lagrangian::Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            width: s.dim(),
            turned: false,
            gate: true,
        };
        let spans = lagrangian::Spans::xms(device, pinned, &f, &shape, |k| s.lwork(k))?;
        let (m, a, ao) = (f.space.n_mo(), counts.act, s.dims.n_ao);
        let orbitals = (ao, m, counts.core, a);
        let combining = fb_mcscf::nac::Spans::new(device, pinned, orbitals, (n, s.dim()))?;
        let (mm, aa) = (m * m, a * a);
        let of = |len| budget.device(0, len);
        Ok(Laid {
            spans: Some((spans, combining)),
            sums: [mm, mm * s.dims.n_aux, mm].map(of),
            integrals: [aa, aa * aa, mm * aa, mm * aa].map(of),
            out: [mm, ao * ao, s.count(), n * s.dim()].map(of),
        })
    }

    fn body(
        laid: &mut Laid,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Report)> {
        let (tenants, combining) = laid.spans.take().expect("laid out once");
        let (mut tenants, mut combining) = (tenants.carve(lease), combining.carve(lease));
        let given = Given {
            b: p.b_mo,
            parity: Parity::None,
            options: &RESPONSE,
        };
        let energies = p.energies.clone();
        let energy = tenants.xms_forward(held, &at(on, p, &energies), &given)?;
        let e_core = active_space(on, held, p, &mut laid.integrals)?;
        let mut solving = Solving {
            on,
            held,
            given: &given,
            energy: &energy,
            sums: &mut laid.sums,
            integrals: &mut laid.integrals,
            out: &mut laid.out,
            e_core,
        };
        let asked = &on.shared.extra.method;
        let (mut adjoints, mut left, mut refused) = (Vec::new(), Vec::new(), None);
        for &(bra, ket) in asked.pairs {
            let pq = pair(&energy.heff, bra, ket)?;
            let t = over_roots(&pq, &energy.rotation);
            let (four, [cas, pt2]) = solving.apart(&mut tenants, &mut combining, p, &pq, &t)?;
            let (folded, csf) = solving.folded(&mut tenants, &mut combining, p, &pq, &energies)?;
            adjoints.extend(four);
            adjoints.push(folded);
            left.push(Left {
                ediff: pq.ediff,
                csf: [cas, pt2, csf],
            });
        }
        if asked.close {
            let (bra, ket) = asked.pairs[0];
            let pq = pair(&energy.heff, bra, ket)?;
            let t = over_roots(&pq, &energy.rotation);
            let close: Vec<f64> = (0..energies.len())
                .map(|r| energies[0] + CLOSE * r as f64)
                .collect();
            let (folded, csf) = solving.folded(&mut tenants, &mut combining, p, &pq, &close)?;
            adjoints.push(folded);
            left.push(Left {
                ediff: pq.ediff,
                csf: [Vec::new(), Vec::new(), csf],
            });
            let alone = solving.combination(&mut combining, p, &t, false, &close, TOLERANCE);
            refused = alone.err().map(|e| (e.kind, e.to_string()));
            for t in at_the_identity(energies.len(), bra, ket) {
                let tolerance = fb_mcscf::nac::tolerance(0.1 * TOLERANCE, pq.ediff);
                let (own, csf) =
                    solving.combination(&mut combining, p, &t, false, &energies, tolerance)?;
                adjoints.push(own);
                left.push(Left {
                    ediff: 1.0,
                    csf: [Vec::new(), Vec::new(), csf],
                });
            }
        }
        Ok((adjoints, Report { left, refused }))
    }
}

/// `over_roots` of the pair at an H_eff and a U of 1, and the one-pair T it
/// is, ½ (e_P e_Qᵀ − e_Q e_Pᵀ), at the eigenvectors' signs, 1.
fn at_the_identity(n: usize, bra: usize, ket: usize) -> [Vec<f64>; 2] {
    let one: Vec<f64> = (0..n * n)
        .map(|at| f64::from(u8::from(at / n == at % n)))
        .collect();
    let apart: Vec<f64> = (0..n * n).map(|at| one[at] * (at / n) as f64).collect();
    let heff = effective_hamiltonian(&apart, &one, &vec![0.0; n * n]);
    let pq = pair(&heff, bra, ket).expect("states a hartree apart");
    let mut own = vec![0.0; n * n];
    (own[bra + n * ket], own[ket + n * bra]) = (0.5, -0.5);
    [over_roots(&pq, &one), own]
}

/// The point `p` with the roots at `energies`.
fn at<'g>(on: &On<'g, Couplings>, p: &SaPoint<'g, '_, '_>, energies: &'g [f64]) -> At<'g> {
    At {
        manager: on.manager,
        dims: &on.shared.dims,
        basis: &on.shared.basis,
        c: p.c,
        h_ao: p.h_ao,
        h_mo: p.h_mo,
        strings: p.sets,
        roots: p.roots,
        weights: p.weights,
        energies,
    }
}

/// The active-space integrals at `p` into `into`; E_core, V_nn in it.
fn active_space(
    on: &On<'_, Couplings>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    into: &mut [DeviceBuf<f64>; 4],
) -> Result<f64> {
    let (s, w) = (on.shared, &on.shared.water);
    on.manager.active_space(
        &s.dims,
        &s.basis,
        held,
        (p.h_ao, p.c, w.n_mo),
        (w.n_core, w.n_act),
        w.e_nuc,
        (&mut *p.work, &mut *p.slab),
        &mut integrals(into),
    )
}

/// The four arrays as the manager writes and the combination reads them.
fn integrals(of: &mut [DeviceBuf<f64>; 4]) -> ActiveSpaceInto<'_> {
    let [h_eff, eri, ppaa, papa] = of.each_mut().map(|x| {
        let len = x.len();
        part_mut(x, 0, len)
    });
    ActiveSpaceInto {
        h_eff,
        eri,
        ppaa,
        papa,
    }
}

impl Solving<'_, '_, '_> {
    /// h_PQ, d^CAS, d^XMS and d^PT2, a solve each, and the CSF terms of
    /// d^CAS and d^PT2.
    fn apart(
        &mut self,
        tenants: &mut lagrangian::Tenants<'_>,
        combining: &mut fb_mcscf::nac::Tenants<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        pq: &Pair,
        t: &[f64],
    ) -> Result<([Adjoint; 4], [Vec<f64>; 2])> {
        let energies = p.energies.clone();
        let gap = root_gap(pq, t, &energies)?;
        let tolerance = fb_mcscf::nac::tolerance(0.1 * TOLERANCE, gap);
        let of_h = pq.tolerance(0.1 * TOLERANCE);
        let h = self.lagrangian(tenants, p, pq, Of::Numerator, of_h)?;
        let (cas, cas_csf) = self.combination(combining, p, t, false, &energies, tolerance)?;
        let xms = self.lagrangian(tenants, p, pq, Of::Rotation, tolerance)?;
        let d = &mut self.out[0];
        let point = at(self.on, p, &energies);
        let of = TransitionDensity {
            energy: self.energy,
            framed: false,
            pair: pq,
            level: None,
        };
        tenants.transition_density(self.held, &point, &of, d)?;
        let zero = vec![0.0; t.len()];
        let (pt2, pt2_csf) = self.combination(combining, p, &zero, true, &energies, tolerance)?;
        Ok(([h, cas, xms, pt2], [cas_csf, pt2_csf]))
    }

    /// The fold with the roots at `energies`, and its CSF term.
    fn folded(
        &mut self,
        tenants: &mut lagrangian::Tenants<'_>,
        combining: &mut fb_mcscf::nac::Tenants<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        pq: &Pair,
        energies: &[f64],
    ) -> Result<(Adjoint, Vec<f64>)> {
        let split = Folded::new(pq, &self.energy.rotation, p.weights, energies)?;
        let d = &mut self.out[0];
        let point = at(self.on, p, energies);
        let of = TransitionDensity {
            energy: self.energy,
            framed: false,
            pair: pq,
            level: Some(&split.level),
        };
        tenants.transition_density(self.held, &point, &of, d)?;
        let (pairs, csf) = self.rhs(combining, p, &split.t, energies)?;
        let len = self.on.shared.count();
        let rhs = download_part(self.held, p.staging, &combining.rhs(), len)?;
        let tolerance = (pq.tolerance(0.1 * TOLERANCE))
            .min(fb_mcscf::nac::tolerance(0.1 * TOLERANCE, split.gap));
        let mut adjoint = self.lagrangian(tenants, p, pq, Of::Folded(&rhs), tolerance)?;
        let zeta = adjoint.pairs.as_mut().expect("ζ's pair matrix");
        (zeta.iter_mut().zip(&pairs)).for_each(|(z, p)| *z += pq.ediff * p);
        Ok((adjoint, csf))
    }

    /// The combination's right-hand side at `t` and D^X: its P and CSF term.
    fn rhs(
        &mut self,
        combining: &mut fb_mcscf::nac::Tenants<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        t: &[f64],
        energies: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (s, w) = (self.on.shared, &self.on.shared.water);
        let [d, motion, ..] = &mut *self.out;
        let pairs = combining.combination_rhs(
            self.on.manager,
            (&s.dims, &s.basis),
            self.held,
            (p.h_ao, p.c, w.n_mo),
            (w.n_core, w.n_act),
            (self.e_core, &integrals(self.integrals)),
            ((p.sets, p.roots), energies),
            (t, Some(part(d, 0, d.len()))),
            motion,
        )?;
        Ok((pairs, self.csf(p)?))
    }

    /// The combination at `t`, at D^X where `density`, solved, and its CSF
    /// term.
    fn combination(
        &mut self,
        combining: &mut fb_mcscf::nac::Tenants<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        t: &[f64],
        density: bool,
        energies: &[f64],
        tolerance: f64,
    ) -> Result<(Adjoint, Vec<f64>)> {
        let (s, w) = (self.on.shared, &self.on.shared.water);
        let n = energies.len();
        let [d, motion, z_o, z_c] = &mut *self.out;
        let mut theta = vec![f64::NAN; n * (n - 1) / 2];
        let combined = combining.combination(
            self.on.manager,
            (&s.dims, &s.basis),
            self.held,
            (p.h_ao, p.c, w.n_mo),
            (w.n_core, w.n_act),
            (self.e_core, &integrals(self.integrals)),
            ((p.sets, p.roots), energies),
            (t, density.then(|| part(d, 0, d.len()))),
            (&mut *p.relaxed, &p.diagonal, tolerance),
            (&mut *z_o, &mut *z_c, &mut theta),
            motion,
        )?;
        let (mm, q) = (w.n_mo.pow(2), s.dims.n_aux);
        let adjoint = Adjoint {
            mix: vec![0.0; n],
            pairs: Some(combined.pairs),
            z_o: down(self.held, p, z_o)?,
            z_c: down(self.held, p, z_c)?,
            theta,
            h_bar: vec![0.0; mm],
            lambda: vec![0.0; mm * q],
            x: vec![0.0; mm],
        };
        Ok((adjoint, self.csf(p)?))
    }

    /// `of`'s Lagrangian at `pq`, its Z-vector to `tolerance`.
    fn lagrangian(
        &mut self,
        tenants: &mut lagrangian::Tenants<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        pq: &Pair,
        of: Of<'_>,
        tolerance: f64,
    ) -> Result<Adjoint> {
        let s = self.on.shared;
        let n = p.weights.len();
        let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
        let mut zc = vec![f64::NAN; s.water.n_mo.pow(2)];
        let [mut z_o, mut z_c] = [s.count(), n * s.dim()].map(|len| vec![f64::NAN; len]);
        let [mut theta, mut zeta] = [rotating, n * (n - 1) / 2].map(|len| vec![f64::NAN; len]);
        let energies = p.energies.clone();
        let point = at(self.on, p, &energies);
        let response = Response {
            relaxed: &mut *p.relaxed,
            diagonal: &p.diagonal,
            tolerance,
            dynamic: None,
            start: None,
            extra: match of {
                Of::Folded(rhs) => Some((rhs, pq.ediff)),
                _ => None,
            },
        };
        let [h_bar, lambda, x] = &mut *self.sums;
        let mut onto = Adjoints {
            h_bar: &mut *h_bar,
            lambda: &mut *lambda,
            x: &mut *x,
        };
        let mut solved = Solved {
            inactive: &mut zc,
            z_o: &mut z_o,
            z_c: &mut z_c,
            theta: &mut theta,
            zeta: &mut zeta,
        };
        let (given, energy) = (self.given, self.energy);
        let responded = if let Of::Rotation = of {
            let of = Rotation {
                space: &Space {
                    counts: s.functional().counts,
                    frozen: 0,
                },
                energy,
                pair: pq,
                b: given.b,
            };
            (tenants.xms_rotation(self.held, &point, &of, response, &mut onto, &mut solved)?)
                .responded
        } else {
            let of = Multistate {
                given: *given,
                energy,
                w: &pq.w,
                rotation: matches!(of, Of::Folded(_)).then_some(pq),
            };
            (tenants.xms_lagrangian(self.held, &point, &of, response, &mut onto, &mut solved)?)
                .responded
        };
        let (pairs, theta) = matrices(p.weights, &zeta, &theta);
        let [h_bar, lambda, x] = &*self.sums;
        Ok(Adjoint {
            mix: responded.mix,
            pairs: Some(pairs),
            z_o,
            z_c,
            theta,
            h_bar: down(self.held, p, h_bar)?,
            lambda: down(self.held, p, lambda)?,
            x: down(self.held, p, x)?,
        })
    }

    /// The CSF term of the basis motion last written.
    fn csf(&mut self, p: &mut SaPoint<'_, '_, '_>) -> Result<Vec<f64>> {
        let basis = &self.on.shared.basis;
        let matrix = down(self.held, p, &self.out[1])?;
        let mut csf = vec![f64::NAN; 3 * basis.natoms() as usize];
        csf_term(basis, &matrix, &mut csf);
        Ok(csf)
    }
}

/// `of` on the host.
fn down(held: &mut Held<'_>, p: &mut SaPoint<'_, '_, '_>, of: &DeviceBuf<f64>) -> Result<Vec<f64>> {
    download_part(held, p.staging, &part(of, 0, of.len()), of.len())
}

/// `a + b`, every element.
fn plus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// `numerator / ediff + csf`, the default options' coupling.
fn over_the_gap(numerator: &[f64], csf: &[f64], ediff: f64) -> Vec<f64> {
    let mut total = vec![f64::NAN; numerator.len()];
    combine(&mut total, (numerator, csf), ediff, (false, false));
    total
}

/// `reference`'s couplings at `pairs`, each fold held to the sum of its
/// pieces; with `close`, the first pair's at close roots held to the fold,
/// and its d^CAS at U = 1 to the pair's own T's.
fn couplings(
    reference: &'static Reference,
    pairs: &'static [(usize, usize)],
    close: bool,
) -> Vec<Coupling> {
    let started = std::time::Instant::now();
    let (mut passes, report) = run(reference, Couplings { pairs, close });
    println!(
        "{}: {} pairs in {:.2} s",
        reference.name,
        pairs.len(),
        started.elapsed().as_secs_f64()
    );
    // The harness's sum has V_nn's gradient, which no coupling has.
    let repulsion = nuclear_repulsion_gradient(&reference.case.water().molecule);
    for d in &mut passes {
        d.iter_mut().zip(&repulsion).for_each(|(d, v)| *d -= v);
    }
    let (of_pairs, rest) = passes.split_at(5 * pairs.len());
    let got: Vec<Coupling> = (of_pairs
        .as_chunks::<5>()
        .0
        .iter()
        .zip(&report.left)
        .zip(pairs))
    .map(|((d, left), pair)| {
        let [cas_csf, pt2_csf, csf] = &left.csf;
        let (cas, pt2) = (plus(&d[1], cas_csf), plus(&d[3], pt2_csf));
        let beside = plus(&plus(&cas, &d[2]), &pt2);
        let total = over_the_gap(&d[0], &beside, left.ediff);
        let folded = over_the_gap(&d[4], csf, left.ediff);
        let off = max_abs_diff(&folded, &total);
        println!(
            "{} {pair:?}: E_Q − E_P {:.4e}; the fold is {off:.1e} off the sum, |d_PQ| {:.3e}",
            reference.name,
            left.ediff,
            norm(&total)
        );
        assert!(off <= SUM, "{pair:?}: the fold is {off:e} off the sum");
        Coupling {
            pieces: [d[0].clone(), cas, d[2].clone(), pt2],
            total,
            folded,
        }
    })
    .collect();
    if close {
        let [folded, unit, own] = rest else {
            panic!("the close fold and the two at U = 1")
        };
        let [near, at_unit, at_own] = &report.left[pairs.len()..] else {
            panic!("what each of them leaves")
        };
        let folded = over_the_gap(folded, &near.csf[2], near.ediff);
        let off = max_abs_diff(&folded, &got[0].folded);
        println!("at roots {CLOSE:e} apart the fold is {off:.1e} off its own");
        assert!(off <= SUM, "at close roots the fold is {off:e} off");
        let (kind, said) = report.refused.expect("d^CAS alone is refused");
        assert_eq!(kind, ErrorKind::Numerical, "{said}");
        assert!(said.contains("which T couples"), "{said}");
        let off = max_abs_diff(&plus(unit, &at_unit.csf[2]), &plus(own, &at_own.csf[2]));
        println!(
            "at U = 1 d^CAS is {off:.1e} off fb_mcscf::nac's, |d^CAS| {:.3e}",
            norm(own)
        );
        assert!(off <= IDENTITY, "at U = 1 d^CAS is {off:e} off");
    }
    got
}

/// `back`, at (Q, P), against `of`, at (P, Q): every piece and both totals.
fn is_antisymmetric(of: &Coupling, back: &Coupling) {
    let pieces = NAMES.into_iter().zip(of.pieces.iter().zip(&back.pieces));
    let totals = [
        ("the sum", (&of.total, &back.total)),
        ("the fold", (&of.folded, &back.folded)),
    ];
    for (name, (d, back)) in pieces.chain(totals) {
        // h_PQ is symmetric.
        let sign = if name == NAMES[0] { -1.0 } else { 1.0 };
        let off: Vec<f64> = d.iter().zip(back).map(|(a, b)| a + sign * b).collect();
        let miss = norm(&off) / norm(d);
        println!("{name}: {miss:.1e} of its norm {:.3e}", norm(d));
        assert!(miss <= ANTISYMMETRIC, "{name} is {miss:e} off");
    }
}

/// States 1 and 2, which the water's plane lets mix.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_fold_is_the_sum_antisymmetric_and_taken_at_close_roots() {
    let got = couplings(&DOUBLET, &[(1, 2), (2, 1)], true);
    is_antisymmetric(&got[0], &got[1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_pairs_fold_is_the_sum_and_antisymmetric() {
    if fast_tests() {
        return;
    }
    let pairs = &[(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)];
    let got = couplings(&EQUAL, pairs, false);
    for k in 0..3 {
        is_antisymmetric(&got[k], &got[k + 3]);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_fold_at_unequal_weights_is_the_sum_and_antisymmetric() {
    if fast_tests() {
        return;
    }
    let got = couplings(&UNEQUAL, &[(0, 2), (2, 0)], false);
    is_antisymmetric(&got[0], &got[1]);
}
