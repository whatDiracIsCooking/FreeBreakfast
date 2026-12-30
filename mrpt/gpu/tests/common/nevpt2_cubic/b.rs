//! The NEVPT2 cubic harness's b^A at one root (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. bx), SC and PC, at [`point`]'s point: L_x, the
//! gradient of L = E_cas + Z·g_orb + z·g_ci + E_corr + ⟨z^c, f⟩ over the
//! parameters x = (κ_nr, c, κ_oo) at the point's multipliers, at a moved
//! point ([`lagrangian_gradient`]), which the set's generator differences
//! along (A, x^A) into b^A = D_A L_x.
//!
//! **The rows** ([`n_param`]): κ_nr over `Pairs`' packed order, the root
//! in its full layout, then κ_oo over [`inactive_pairs`], each orbital
//! row the packed derivative ∂L/∂κ_pq (p > q) along C → C e^K, K_pq = κ_pq
//! (`docs/nevpt2_cubic.md`, "Conventions"), the root's along c → e^𝒦 c.
//! Each row is the derivative in the moved point's own frame (C′ e^K,
//! e^𝒦 c′): it differs from the derivative over the global parameters by
//! a Jacobian 1 + O(x), which b^A does not see, L_x being zero at the
//! point. Under SC the checks and the array keep the in-irrep rows alone
//! ([`cross_irrep`]).
//!
//! **L_x at a moved point** (C′, c′ from `Point::inputs_at`, the manager,
//! h and B at R; B in the manager's gauge, the one `orbital_source`
//! contracts Λ against):
//!
//! - **E_corr + Φ**, as `nevpt2_response`'s stage 3 takes them:
//!   `sc_adjoint` over the contraction's walk backwards (PC's at its
//!   floor), `zc::adjoint` at the held z^c added onto it, and
//!   `orbital_source` over the sums: A's p > q entries are the orbital
//!   rows, Q y the root's, Q = 1 − c′ c′ᵀ.
//! - **E_cas + Z·g_orb + z·g_ci**: with G = 2 (F − Fᵀ) the full orbital
//!   gradient at (C′, c′) (`fock::build`'s F), the orbital rows
//!   `G + G′_Z + [K(Z), G] + G′_z`, where G′_Z is G's derivative along
//!   C′ (1 + ε K(Z)) at c′ and [K, G] = K G − G K the frame term of the
//!   gradient's own frame moving with the orbitals (`common::corrected`
//!   holds half of it, the symmetric Hessian's), and G′_z = ½ (G at c′ +
//!   Qz − G at c′ − Qz), exact, G being affine in the RDMs; the root's rows
//!   `Q (2 H c′ + 2 (H − E) z − 4 (z·c′) (H − E) c′ + 2 H′_Z c′)`, H the
//!   active space's Hamiltonian at C′ (one sigma), H′_Z its derivative
//!   along the same line. G′_Z and H′_Z are the five-point stencil at max
//!   |ε K(Z)| = 0.1, exact for F and H, of degree four in C, to rounding
//!   (the symmetry gate's F′ stencil, `nevpt2::lagrangian`).
//!
//! **The global form** ([`evaluate_nr`] at [`Frame::Global`]): along x^d's κ_nr alone
//! (its inactive blocks dropped), the multipliers' terms as the CASSCF
//! cubic takes them, z·∇_λ E at e^K (`docs/casscf_cubic.md`, "A state
//! average's root"), not in the moved point's own frame. Since
//! e^{K + t Z} = e^K e^{t J(K) Z}, J(K) Z = Σ_k (−1)^k ad_K^k Z / (k + 1)!,
//! Z·g_orb is ½ ⟨J(K) K(Z), G⟩ over every block, and z·g_ci the same of
//! the root's generator: 2 (H c′)·(J′(Ω) Z_c) c′, Ω = u c₀ᵀ − c₀ uᵀ the
//! root's rotation and Z_c = z c₀ᵀ − c₀ zᵀ, J′(Ω) Z_c = Σ_k ad_Ω^k Z_c /
//! (k + 1)! (the series conjugated by e^Ω). At K = 0 both are the own
//! frame's.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use std::sync::Mutex;

use fb_ci::rdm::{self, Parity};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::adjoint::{orbital_source, sc_adjoint};
use fb_mrpt::nevpt2::zc;

use super::super::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Moved, Multipliers, Run, Shared,
};
use super::super::pass::{download, upload};
use super::super::{kappa_of, rotated};
use super::point::{self, Point};

/// The stencil's reach: max |s K(Z)|.
const REACH: f64 = 0.1;

/// The inactive pairs p > q, both core or both virtual, q-major: κ_oo's
/// rows.
pub(crate) fn inactive_pairs(m: usize, (nc, na): (usize, usize)) -> Vec<(usize, usize)> {
    let space = |p: usize| match p {
        p if p < nc => 0,
        p if p < nc + na => 1,
        _ => 2,
    };
    (0..m)
        .flat_map(|q| (q + 1..m).map(move |p| (p, q)))
        .filter(|&(p, q)| space(p) == space(q) && space(p) != 1)
        .collect()
}

/// The point's parameters: κ_nr's packed pairs, the root's full layout and
/// κ_oo's pairs.
pub(crate) fn n_param(p: &Point) -> usize {
    let w = &p.water;
    let pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the point's pairs");
    pairs.count() + p.root.len() + inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len()
}

/// The rows that move the point out of its irrep: those that rotate an
/// orbital of one irrep into the other's, and the root's over determinants
/// of the other irrep than its own. The point is Cs (planar), its orbitals
/// a′ or a″ by h_MO's blocks at the point (an entry past 1e-9 joins two
/// orbitals); a determinant's irrep is the parity of its electrons in the
/// active orbitals outside the first active one's irrep, the root's that of
/// its largest component (the water's active orbitals are all a′, so none
/// of its root rows is one). SC's E_corr is not differentiable along such a
/// row: it populates perturbers empty by symmetry
/// (`docs/nevpt2_gradient.md`, "Perturbers empty by symmetry"), so SC's
/// checks and its array keep the other rows alone.
pub(crate) fn cross_irrep(p: &Point) -> Vec<bool> {
    let w = &p.water;
    let (m, h) = (w.n_mo, &p.h_mo);
    let mut irrep = vec![usize::MAX; m];
    let mut next = 0;
    for start in 0..m {
        if irrep[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        irrep[start] = next;
        while let Some(at) = stack.pop() {
            for q in 0..m {
                if irrep[q] == usize::MAX && h[at + m * q].abs() > 1e-9 {
                    irrep[q] = next;
                    stack.push(q);
                }
            }
        }
        next += 1;
    }
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    let mut cross = vec![false; n_param(p)];
    for q in 0..m {
        for pp in q + 1..m {
            if let Some(at) = pairs.position(pp, q) {
                cross[at] = irrep[pp] != irrep[q];
            }
        }
    }
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).expect("the point's strings"),
        StringSet::new(w.n_act, w.electrons.1).expect("the point's strings"),
    );
    let other: u64 = (0..w.n_act)
        .filter(|&k| irrep[w.n_core + k] != irrep[w.n_core])
        .map(|k| 1 << k)
        .sum();
    let parity: Vec<u32> = (alpha.strings().iter())
        .flat_map(|a| {
            (beta.strings().iter())
                .map(move |b| ((a & other).count_ones() + (b & other).count_ones()) % 2)
        })
        .collect();
    let largest = (0..p.root.len())
        .max_by(|&i, &j| p.root[i].abs().total_cmp(&p.root[j].abs()))
        .expect("a root");
    let count = pairs.count();
    for (k, &d) in parity.iter().enumerate() {
        cross[count + k] = d != parity[largest];
    }
    let at = count + p.root.len();
    for (k, &(pp, q)) in inactive_pairs(m, (w.n_core, w.n_act)).iter().enumerate() {
        cross[at + k] = irrep[pp] != irrep[q];
    }
    cross
}

/// A parameter vector `v` ([`n_param`]'s rows) as the antisymmetric K
/// (`n_mo²`, column-major) and the root's part.
pub(crate) fn unpacked(p: &Point, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    let (count, dim) = (pairs.count(), p.root.len());
    let mut k = kappa_of(&pairs, m, &v[..count]);
    for (&(pp, q), x) in inactive_pairs(m, (w.n_core, w.n_act))
        .iter()
        .zip(&v[count + dim..])
    {
        k[pp + m * q] = *x;
        k[q + m * pp] = -x;
    }
    (k, v[count..count + dim].to_vec())
}

/// e^𝒦 c, 𝒦 = t (v cᵀ − c vᵀ): c cos|u| + û sin|u|, u = t (v − (c·v) c).
pub(crate) fn sphere(c: &[f64], v: &[f64], t: f64) -> Vec<f64> {
    let along: f64 = c.iter().zip(v).map(|(a, b)| a * b).sum();
    let u: Vec<f64> = (v.iter().zip(c))
        .map(|(v, c)| t * (v - along * c))
        .collect();
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (cos, sinc) = match norm > 0.0 {
        true => (norm.cos(), norm.sin() / norm),
        false => (1.0, 1.0),
    };
    (c.iter().zip(&u))
        .map(|(c, u)| cos * c + sinc * u)
        .collect()
}

/// What one evaluation leaves: L_x ([`n_param`]'s rows), its parts apart,
/// L's terms from its own pieces (`water::Terms::all`'s order), and
/// `water::Moved`'s L terms at each of the job's local moves.
pub(crate) struct Evaluated {
    pub gradient: Vec<f64>,
    /// L_x's three parts over the same rows, summing to it to rounding, in
    /// the module's own frame: N's (E_corr + Φ: A and y), E_cas's (G and
    /// the root's 2 H c′) and Z·g's (G′_Z + [K(Z), G] + G′_z on the
    /// orbital rows; 2 (H − E) z − 4 (z·c′) (H − E) c′ + 2 H′_Z c′ the
    /// root's), each root part projected by Q.
    pub parts: [Vec<f64>; 3],
    pub terms: [f64; 6],
    pub values: Vec<[f64; 6]>,
}

/// One evaluation at the plan's geometry: a point's contraction, its walk's
/// floor, C′ (`n_ao × n_mo`), c′ and the multipliers held.
struct Eval {
    /// The global form's K, u and c₀ ([`Frame::Global`]); none for
    /// the own frame.
    global: Option<Global>,
    contraction: Contraction,
    floor: f64,
    c: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
}

/// The global form's generators at an evaluation: K (`n_mo²`,
/// column-major), the root's rotation u and the point's root c₀.
struct Global {
    k: Vec<f64>,
    u: Vec<f64>,
    c0: Vec<f64>,
}

/// The plan's extra: the evaluations, and the local moves `(v, t)` L is
/// valued at by `water::Moved` at each: C′ e^{t K_v}, e^{t 𝒦_v} c′.
struct Job {
    evals: Vec<Eval>,
    values: Vec<(Vec<f64>, Vec<f64>, f64)>,
}

/// L_x and `Moved`'s L at the moves, at R₀ + `s d` and the parameters
/// `s x^d` of each of `points` ([`Point::along`], [`Point::inputs_at`]),
/// PC's walk at `floor`; one plan at R.
///
/// # Panics
/// If a plan fails.
pub(crate) fn evaluate(
    points: &[&Point],
    (s, d): (f64, &[f64]),
    floor: f64,
    values: &[(Vec<f64>, f64)],
) -> Vec<Evaluated> {
    evaluate_on(points, (s, d), floor, values, None)
}

/// The frame of the multipliers' terms along κ_nr alone ([`evaluate_nr`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Frame {
    /// The moved orbitals' own, as [`evaluate`]'s.
    Own,
    /// The CASSCF cubic's global form (the module's).
    Global,
}

/// [`evaluate`] along x^d's κ_nr alone and its root part, the
/// multipliers' terms in `frame`.
///
/// # Panics
/// If a plan fails.
pub(crate) fn evaluate_nr(
    points: &[&Point],
    (s, d): (f64, &[f64]),
    floor: f64,
    frame: Frame,
) -> Vec<Evaluated> {
    evaluate_on(points, (s, d), floor, &[], Some(frame))
}

/// x^d's κ less its inactive blocks at `p`: κ_nr alone.
fn nonredundant(p: &Point, kappa: &mut [f64]) {
    let w = &p.water;
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    for q in 0..m {
        for pp in 0..m {
            if pp == q || pairs.position(pp.max(q), pp.min(q)).is_none() {
                kappa[pp + m * q] = 0.0;
            }
        }
    }
}

/// [`evaluate`]'s and [`evaluate_nr`]'s body, the latter's along κ_nr
/// alone in the frame `nr`.
fn evaluate_on(
    points: &[&Point],
    (s, d): (f64, &[f64]),
    floor: f64,
    values: &[(Vec<f64>, f64)],
    nr: Option<Frame>,
) -> Vec<Evaluated> {
    let r: Vec<f64> = d.iter().map(|x| s * x).collect();
    let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
    let evals: Vec<Eval> = (points.iter())
        .map(|p| {
            let mut x = p.along(d);
            if nr.is_some() {
                nonredundant(p, &mut x.kappa);
            }
            let (kappa, c_dot) = (scale(&x.kappa), scale(&x.c_dot));
            let at = p.inputs_at(&r, (&kappa, &c_dot));
            let along = dot(&p.root, &c_dot);
            Eval {
                global: (nr == Some(Frame::Global)).then(|| Global {
                    u: (c_dot.iter().zip(&p.root))
                        .map(|(d, c)| d - along * c)
                        .collect(),
                    k: kappa,
                    c0: p.root.clone(),
                }),
                contraction: p.contraction,
                floor: match p.contraction {
                    Contraction::Sc => 0.0,
                    Contraction::Pc => floor,
                },
                c: at.c,
                root: at.root,
                zc: p.multipliers.zc.clone(),
                z_o: p.multipliers.z_o.clone(),
                z_c: p.multipliers.z_c.clone(),
            }
        })
        .collect();
    let values = (values.iter())
        .map(|(v, t)| {
            let (k, c) = unpacked(points[0], v);
            (k, c, *t)
        })
        .collect();
    let water = points[0].water_at(&r, evals[0].c.clone());
    let plan = water::run_on(water, points[0].case.bases, Probe, Job { evals, values });
    let out = plan.output(Probe);
    let mut held = out.got.lock().expect("unpoisoned");
    let got = std::mem::take(&mut *held);
    drop(held);
    got
}

/// L_x at R₀ + `s d` and the parameters `s x^d` ([`evaluate`]'s), PC's
/// walk at [`point::PC_FLOOR`].
pub(crate) fn lagrangian_gradient(point: &Point, s: f64, d: &[f64]) -> Vec<f64> {
    let mut got = evaluate(&[point], (s, d), point::PC_FLOOR, &[]);
    got.pop().expect("one evaluation").gradient
}

/// The probe's own buffers on gpu0.
struct Bufs {
    c: DeviceBuf<f64>,
    c_moved: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    other: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    zc: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    work: Vec<f64>,
}

struct ProbeOutput {
    cas: Cas,
    moved: Moved,
    bufs: Bufs,
    got: Mutex<Vec<Evaluated>>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The active space and the Fock at C′ (or the stencil's moved C) and the
/// RDMs in γ.
struct Fock {
    e_core: f64,
    energy: f64,
    /// The generalized F, `n_mo²`, and g over the packed pairs.
    f: Vec<f64>,
    g: Vec<f64>,
    h_eff: Vec<f64>,
    eri: Vec<f64>,
}

/// 2 (F − Fᵀ).
fn antisymmetric(f: &[f64], m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|at| {
            let (p, q) = (at % m, at / m);
            2.0 * (f[p + m * q] - f[q + m * p])
        })
        .collect()
}

/// `a b`, both `n × n`, column-major.
pub(super) fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    matmul(a, b, n, n, n)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Σ_k sign^k ad_a^k x / (k + 1)!, `n × n` column-major, ad_a x = a x −
/// x a, to the last term that moves it.
fn series(a: &[f64], x: &[f64], n: usize, sign: f64) -> Vec<f64> {
    let (mut term, mut out) = (x.to_vec(), x.to_vec());
    for k in 1..40 {
        let (left, right) = (product(a, &term, n), product(&term, a, n));
        let scale = sign / f64::from(k + 1);
        term = (left.iter().zip(&right))
            .map(|(l, r)| scale * (l - r))
            .collect();
        let largest = term.iter().fold(0.0_f64, |l, t| l.max(t.abs()));
        out.iter_mut().zip(&term).for_each(|(o, t)| *o += t);
        if largest <= f64::EPSILON * f64::EPSILON {
            break;
        }
    }
    out
}

/// The generator `v cᵀ − c vᵀ`, `n × n` column-major.
fn outer(v: &[f64], c: &[f64]) -> Vec<f64> {
    let n = c.len();
    (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            v[i] * c[j] - c[i] * v[j]
        })
        .collect()
}

/// `a x`, a `n × n` column-major.
fn apply(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (0..n).map(|j| a[i + n * j] * x[j]).sum())
        .collect()
}

impl Bufs {
    /// [`Fock`] at the orbitals in `c_moved` when `moved`, else `c`.
    fn fock_at<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut water::Point<'_, '_, '_>,
        moved: bool,
    ) -> Result<Fock> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let count = s.count();
        let c = part(if moved { &self.c_moved } else { &self.c }, 0, n * m);
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (p.h_ao, c, m),
            (nc, a),
            w.e_nuc,
            (&mut *p.work, &mut *p.slab),
            &mut into,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let end = self.host.take().expect("the host end is home");
        let (energy, end) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, c, m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        self.host = Some(end);
        Ok(Fock {
            e_core,
            energy,
            f: download(held, &mut self.host, &self.matrices[2], m * m)?,
            g: download(held, &mut self.host, &self.matrices[3], count)?,
            h_eff: download(held, &mut self.host, &self.integrals[0], a * a)?,
            eri: download(held, &mut self.host, &self.integrals[1], a.pow(4))?,
        })
    }

    /// γ and Γ of the vector in `other` when `other`, else c′.
    fn rdms<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &water::Point<'_, '_, '_>,
        other: bool,
    ) -> Status {
        let (a, dim) = (s.water.n_act, s.dim());
        let x = part(if other { &self.other } else { &self.vector }, 0, dim);
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            &[1.0],
            &x,
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.scratch,
        )
    }

    /// H x over the active space `fock` holds, x in `other` when `other`,
    /// else c′.
    fn sigma<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &mut water::Point<'_, '_, '_>,
        fock: &Fock,
        other: bool,
    ) -> Result<Vec<f64>> {
        let dim = s.dim();
        let end = self.host.take().expect("the host end is home");
        let end = (p.spare)
            .set_integrals(
                held.gpu(0).stream(),
                fock.e_core,
                &fock.h_eff,
                &fock.eri,
                end,
            )?
            .sync()?;
        self.host = Some(end);
        let x = part(if other { &self.other } else { &self.vector }, 0, dim);
        p.spare.apply(
            held.gpu(0),
            p.sets.0,
            p.sets.1,
            CiLayout::Full,
            &x,
            &mut part_mut(&mut self.sigma, 0, dim),
            &mut self.scratch,
        )?;
        download(held, &mut self.host, &self.sigma, dim)
    }

    /// L_x at `e` (the module's doc), its parts and L's terms from the
    /// same pieces, no moves' values.
    #[expect(clippy::too_many_lines, reason = "L_x, term by term")]
    fn gradient<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut water::Point<'_, '_, '_>,
        b_rows: &[f64],
        e: &Eval,
    ) -> Result<Evaluated> {
        let f = s.functional();
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (mm, dim) = (m * m, s.dim());
        let pairs = Pairs::new(m, nc, a)?;
        let host_h = water::host_h_mo(n, &w.h, &e.c, m);
        let host_b = water::host_b_mo(&s.dims, &s.basis, b_rows, &e.c, m);
        upload(held, &mut self.host, &e.c, &mut self.c)?;
        upload(held, &mut self.host, &e.root, &mut self.vector)?;
        upload(held, &mut self.host, &host_h, &mut self.h_mo)?;
        upload(held, &mut self.host, &host_b, &mut self.b_mo)?;
        upload(held, &mut self.host, &e.zc, &mut self.zc)?;
        {
            let stream = held.gpu(0).stream();
            stream.zero(&mut part_mut(&mut self.h_bar, 0, mm))?;
            stream.zero(&mut part_mut(&mut self.lambda, 0, q * mm))?;
            stream.zero(&mut part_mut(&mut self.y, 0, dim))?;
        }

        // E_corr backwards over the contraction's walk, then Φ's at the
        // held z^c added, then A over the sums.
        let e_corr = {
            let gpu = held.gpu(0);
            let Self {
                h_mo,
                b_mo,
                vector,
                arrays,
                bars,
                h_bar,
                lambda,
                y,
                host,
                host_info,
                info,
                scratch,
                ..
            } = self;
            let (energies, _) = sc_adjoint(
                gpu,
                &f,
                (part(h_mo, 0, mm), part(b_mo, 0, q * mm)),
                p.sets,
                (&part(vector, 0, dim), Parity::None),
                |built, energy_bars, onto, host, scratch| {
                    water::walk_at(
                        (e.contraction, e.floor),
                        gpu,
                        &f,
                        (built, energy_bars, onto, host, scratch),
                        (host_info, info),
                    )
                },
                (arrays, bars),
                (
                    &mut part_mut(h_bar, 0, mm),
                    &mut part_mut(lambda, 0, q * mm),
                    &mut part_mut(y, 0, dim),
                ),
                host,
                scratch,
            )?;
            energies.total
        };
        let phi = zc::adjoint(
            held.gpu(0),
            &f,
            (part(&self.h_mo, 0, mm), part(&self.b_mo, 0, q * mm)),
            (&mut *p.spare, p.sets),
            (&[1.0], part(&self.vector, 0, dim)),
            part(&self.zc, 0, mm),
            (
                &mut part_mut(&mut self.h_bar, 0, mm),
                &mut part_mut(&mut self.lambda, 0, q * mm),
                &mut part_mut(&mut self.y, 0, dim),
                &mut part_mut(&mut self.w_act, 0, a * a),
            ),
            (&mut self.host, &mut self.work),
            &mut self.scratch,
        )?;
        orbital_source(
            manager,
            (&s.dims, &s.basis),
            held,
            &f,
            part(&self.c, 0, n * m),
            (
                part(&self.h_mo, 0, mm),
                part(&self.h_bar, 0, mm),
                part(&self.lambda, 0, q * mm),
            ),
            (
                &mut part_mut(&mut self.x, 0, mm),
                &mut part_mut(&mut self.a, 0, mm),
            ),
            &mut self.host,
            &mut self.scratch,
        )?;
        let a_n = download(held, &mut self.host, &self.a, mm)?;
        let y_n = download(held, &mut self.host, &self.y, dim)?;

        // G′_z: G at c′ ± Qz.
        let c = &e.root;
        let z = &e.z_c;
        let zc_along = dot(z, c);
        let zq: Vec<f64> = (z.iter().zip(c)).map(|(z, c)| z - zc_along * c).collect();
        let mut g_ci = vec![0.0; mm];
        for (sign, weight) in [(1.0, 0.5), (-1.0, -0.5)] {
            let v: Vec<f64> = (c.iter().zip(&zq)).map(|(c, u)| c + sign * u).collect();
            upload(held, &mut self.host, &v, &mut self.other)?;
            self.rdms(s, held, p, true)?;
            let g = antisymmetric(&self.fock_at(s, manager, held, p, false)?.f, m);
            g_ci.iter_mut().zip(g).for_each(|(o, g)| *o += weight * g);
        }

        // The centre: G, H c′ and H z.
        self.rdms(s, held, p, false)?;
        let centre = self.fock_at(s, manager, held, p, false)?;
        let g0 = antisymmetric(&centre.f, m);
        let h_c = self.sigma(s, held, p, &centre, false)?;
        upload(held, &mut self.host, z, &mut self.other)?;
        let h_z = self.sigma(s, held, p, &centre, true)?;
        let energy = dot(c, &h_c);

        // G′_Z and H′_Z c′ along C′ (1 + ε K(Z)).
        let k = kappa_of(&pairs, m, &e.z_o);
        let reach = k.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let (mut g_z, mut h_zc) = (vec![0.0; mm], vec![0.0; dim]);
        if reach > 0.0 {
            let step = REACH / reach;
            // Each term over W s as it lands, not `accumulate`'s one division.
            for &(o, weight) in FIRST_5.points() {
                let (o, weight) = (f64::from(o), f64::from(weight));
                let eps = o * step;
                let mut moved = e.c.clone();
                for j in 0..m {
                    for l in 0..m {
                        let kl = eps * k[l + m * j];
                        if kl != 0.0 {
                            for i in 0..n {
                                moved[i + n * j] += e.c[i + n * l] * kl;
                            }
                        }
                    }
                }
                upload(held, &mut self.host, &moved, &mut self.c_moved)?;
                let at = self.fock_at(s, manager, held, p, true)?;
                let scale = weight / (f64::from(FIRST_5.denominator()) * step);
                for (o, g) in g_z.iter_mut().zip(antisymmetric(&at.f, m)) {
                    *o += scale * g;
                }
                for (o, h) in h_zc.iter_mut().zip(self.sigma(s, held, p, &at, false)?) {
                    *o += scale * h;
                }
            }
        }

        // The orbital rows: G + G′_Z + [K(Z), G] + G′_z + A.
        let (kg, gk) = (product(&k, &g0, m), product(&g0, &k, m));
        let orbital: Vec<f64> = (0..mm)
            .map(|at| g0[at] + g_z[at] + kg[at] - gk[at] + g_ci[at] + a_n[at])
            .collect();
        // The root's: Q (2 H c + 2 (H − E) z − 4 (z·c) (H − E) c + 2 H′_Z c + y).
        let along = dot(z, c);
        let raw: Vec<f64> = (0..dim)
            .map(|i| {
                let residual = h_c[i] - energy * c[i];
                2.0 * h_c[i] + 2.0 * (h_z[i] - energy * z[i]) - 4.0 * along * residual
                    + 2.0 * h_zc[i]
                    + y_n[i]
            })
            .collect();
        // The rows of an orbital matrix and a root vector: the packed pairs,
        // the root's projected by Q, then κ_oo's.
        let rows = |orbital: &[f64], raw: &[f64]| {
            let on = dot(raw, c);
            let mut out = vec![0.0; pairs.count()];
            for qq in 0..m {
                for pp in qq + 1..m {
                    if let Some(at) = pairs.position(pp, qq) {
                        out[at] = orbital[pp + m * qq];
                    }
                }
            }
            out.extend((raw.iter().zip(c)).map(|(r, c)| r - on * c));
            out.extend((inactive_pairs(m, (nc, a)).iter()).map(|&(pp, qq)| orbital[pp + m * qq]));
            out
        };
        let gradient = rows(&orbital, &raw);
        // The parts apart: N's (A, y), E_cas's (G, 2 H c′) and Z·g's.
        let z_orbital: Vec<f64> = (0..mm)
            .map(|at| g_z[at] + kg[at] - gk[at] + g_ci[at])
            .collect();
        let z_root: Vec<f64> = (0..dim)
            .map(|i| {
                let residual = h_c[i] - energy * c[i];
                2.0 * (h_z[i] - energy * z[i]) - 4.0 * along * residual + 2.0 * h_zc[i]
            })
            .collect();
        let cas_root: Vec<f64> = h_c.iter().map(|h| 2.0 * h).collect();
        let parts = [
            rows(&a_n, &y_n),
            rows(&g0, &cas_root),
            rows(&z_orbital, &z_root),
        ];

        let ci: f64 = (0..dim)
            .map(|i| 2.0 * (h_c[i] - energy * c[i]) * z[i])
            .sum();
        let terms = match &e.global {
            None => [
                centre.energy + e_corr + dot(&centre.g, &e.z_o) + ci + phi,
                centre.energy,
                e_corr,
                dot(&centre.g, &e.z_o),
                ci,
                phi,
            ],
            Some(global) => {
                let orbital = 0.5 * dot(&series(&global.k, &k, m, -1.0), &g0);
                let (omega, zc) = (outer(&global.u, &global.c0), outer(z, &global.c0));
                let turned = series(&omega, &zc, dim, 1.0);
                let ci = 2.0 * dot(&h_c, &apply(&turned, c, dim));
                [
                    centre.energy + e_corr + orbital + ci + phi,
                    centre.energy,
                    e_corr,
                    orbital,
                    ci,
                    phi,
                ]
            }
        };
        Ok(Evaluated {
            gradient,
            parts,
            terms,
            values: Vec::new(),
        })
    }
}

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "b";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (ad, ap) = f.adjoint_scratch(dim)?;
        let (wd, wp) = water::walks_scratch(s)?;
        let (zd, zp, zw) = zc::adjoint_scratch(&f, 1, &sizing);
        let (sd, sp) = f.source_scratch(n);
        let scratch = [
            ad,
            wd,
            zd,
            sd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            ap,
            wp,
            zp,
            sp,
            n * m,
            q * m * m,
            dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        let bufs = Bufs {
            c: dev(n * m),
            c_moved: dev(n * m),
            vector: dev(dim),
            other: dev(dim),
            sigma: dev(dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(f.arrays_len()),
            bars: dev(f.arrays_len()),
            h_bar: dev(m * m),
            lambda: dev(q * m * m),
            y: dev(dim),
            w_act: dev(a * a),
            x: dev(m * m),
            a: dev(m * m),
            zc: dev(m * m),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
            work: vec![0.0; zw],
        };
        Ok(ProbeOutput {
            cas,
            moved: Moved::new(s, budget)?,
            bufs,
            got: Mutex::new(Vec::new()),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (n, m) = (s.dims.n_ao, s.water.n_mo);
        let ProbeOutput {
            cas,
            moved,
            bufs,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        cas.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            for e in &s.extra.evals {
                let mut evaluated = bufs.gradient(s, manager, held, &mut p, &b_rows, e)?;
                let mult = Multipliers {
                    z_o: &e.z_o,
                    z_c: &e.z_c,
                    zc: &e.zc,
                };
                for (k, v, t) in &s.extra.values {
                    let c = rotated(&e.c, n, m, k, *t);
                    let root = sphere(&e.root, v, *t);
                    let at = (&c[..], &root[..]);
                    let terms = moved.lagrangian(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        e.contraction,
                        at,
                        &mult,
                    )?;
                    evaluated.values.push(terms.all());
                }
                got.push(evaluated);
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
