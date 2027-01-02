//! The NEVPT2 cubic harness's multiplier term λ·D_ab g (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. cubic's second sum), SC and PC, at
//! [`point`](super::point)'s point: the mixed second central difference
//! along (a, x^a) and (b, x^b) of the constraints g = (g_orb, g_ci, f) at a
//! moved point, contracted with a caller's fixed multipliers λ = (Z, z, z^c)
//! ([`water::Multipliers`]), its g_cas share (Z·g_orb + z·g_ci) and its f
//! share (⟨z^c, f⟩) apart.
//!
//! - **g at a moved point** ([`constraints_at`]): at R₀ + r and the
//!   parameters (κ, ċ), `Point::inputs_at`'s C′ and c′, one plan at R: the
//!   active space at C′ and the Fock by `fock::build` at c′'s RDMs, so g_orb
//!   over the packed pairs and f = F^I + F^A (`n_mo²`), and g_ci =
//!   2 (H₀ − E) c′ by the spare sigma over C′'s active space, as
//!   `water::Moved::lagrangian` forms the three terms it contracts. g_orb is
//!   the gradient in C′'s own frame, the fixture's own-frame constraint
//!   (G′_Z + [K(Z), G], as `b.rs`).
//! - **The difference** ([`second`]): at s = k h, k in [`RUNGS`], the four
//!   corners R₀ + σ_a s a + σ_b s b with the parameters σ_a s x^a + σ_b s x^b
//!   (`Point::along`), D(s) = Σ σ_a σ_b g / (4 s²), each row of g; corners
//!   that coincide (a = b) taken once. Its error is O(s²): Richardson's
//!   R = (4 D(h) − D(2h)) / 3.
//! - **The term** ([`Second::term`], [`multiplier_term`]): ⟨λ, D(k h)⟩ for each share, beside
//!   one evaluation's rounding σ on the contraction (each row's
//!   [`Constraint::rounding`] times |λ|'s sum) and, for multipliers that
//!   carry a bar, the bars propagated through |R_ab g| row by row. Its
//!   error bar ([`Term::richardson`]) is |R(h) − R(2h)| plus R's rounding,
//!   1.5 σ / h² (R's weights 4/3 on D(h)'s σ/h² and 1/3 on D(2h)'s σ/4h²),
//!   plus the propagated bars.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fd::extrapolated;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::fock::{self, Matrices};

use super::super::nevpt2_water::{self as water, Cas, EriS, Multipliers, Run, Shared};
use super::super::pass::{download, upload};
use super::point::Point;
use super::straight::TRIPLES;

/// The ladder's steps, in units of the call's h.
pub(crate) const RUNGS: [f64; 3] = [1.0, 2.0, 4.0];

/// g at one moved point: g_orb over the packed pairs, g_ci in the root's
/// full layout, f = F^I + F^A (`n_mo²` column-major).
#[derive(Clone, Debug)]
pub(crate) struct Constraint {
    pub orbital: Vec<f64>,
    pub ci: Vec<f64>,
    pub f: Vec<f64>,
    /// One evaluation's rounding bound on each row: n_aux unit roundoffs
    /// of the largest of |f| and |E_cas| (the Fock's fitted sums and H₀'s
    /// rows, each a sum of at most n_aux products of that scale).
    pub rounding: f64,
    /// The root's energy ⟨c|H|c⟩, the core and V_nn in it; a combination's
    /// the weighted sum.
    pub energy: f64,
}

impl Constraint {
    /// Σ_k w_k g_k over `terms`, the rounding the largest of theirs.
    pub(crate) fn combined(terms: &[(f64, &Self)]) -> Self {
        let first = terms[0].1;
        let mut out = Self {
            orbital: vec![0.0; first.orbital.len()],
            ci: vec![0.0; first.ci.len()],
            f: vec![0.0; first.f.len()],
            rounding: 0.0,
            energy: 0.0,
        };
        for (w, g) in terms {
            for (o, x) in [
                (&mut out.orbital, &g.orbital),
                (&mut out.ci, &g.ci),
                (&mut out.f, &g.f),
            ] {
                o.iter_mut().zip(x.iter()).for_each(|(o, x)| *o += w * x);
            }
            out.rounding = out.rounding.max(g.rounding);
            out.energy += w * g.energy;
        }
        out
    }

    /// ⟨λ, g⟩'s two shares: Z·g_orb + z·g_ci, then ⟨z^c, f⟩.
    pub(crate) fn shares(&self, l: &Multipliers<'_>) -> [f64; 2] {
        [
            dot(&self.orbital, l.z_o) + dot(&self.ci, l.z_c),
            dot(&self.f, l.zc),
        ]
    }

    /// Each share's |g| contracted with `bars`, row by row.
    pub(crate) fn propagated(&self, bars: &Multipliers<'_>) -> [f64; 2] {
        let abs = |g: &[f64], b: &[f64]| g.iter().zip(b).map(|(g, b)| g.abs() * b).sum::<f64>();
        [
            abs(&self.orbital, bars.z_o) + abs(&self.ci, bars.z_c),
            abs(&self.f, bars.zc),
        ]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn one_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

/// g at R₀ + `r` and the parameters `(kappa, c_dot)` of each of `corners`
/// (the module's "g at a moved point"): `Point::inputs_at`, then one plan
/// at R.
///
/// # Panics
/// If a plan fails.
pub(crate) fn constraints_at(
    point: &Point,
    corners: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
) -> Vec<Constraint> {
    (corners.iter())
        .map(|(r, kappa, c_dot)| {
            let at = point.inputs_at(r, (kappa, c_dot));
            let water = point.water_at(r, at.c.clone());
            let plan = water::run_on(water, point.case.bases, Probe, (at.c, at.root));
            let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
            got.expect("the probe ran")
        })
        .collect()
}

/// D(k h) of g along `(a, b)`, k in [`RUNGS`] (the module's "The
/// difference").
pub(crate) struct Second {
    pub h: f64,
    pub d: [Constraint; 3],
}

/// The mixed second central difference of g along the unit Cartesian
/// directions `(a, b)` at `point`, at h, 2h and 4h.
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn second(point: &Point, (a, b): (&[f64], &[f64]), h: f64) -> Second {
    let (xa, xb) = (point.along(a), point.along(b));
    let signs = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
    let mix = |u: &[f64], v: &[f64], (p, q): (f64, f64)| -> Vec<f64> {
        u.iter().zip(v).map(|(u, v)| p * u + q * v).collect()
    };
    let mut corners: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    let mut index: HashMap<Vec<u64>, usize> = HashMap::new();
    let mut at: Vec<[(f64, usize); 4]> = Vec::new();
    for k in RUNGS {
        let s = k * h;
        let mut rung = [(0.0, 0); 4];
        for (slot, (p, q)) in rung.iter_mut().zip(signs) {
            let weights = (p * s, q * s);
            let corner = (
                mix(a, b, weights),
                mix(&xa.kappa, &xb.kappa, weights),
                mix(&xa.c_dot, &xb.c_dot, weights),
            );
            let key: Vec<u64> = (corner.0.iter().chain(&corner.1).chain(&corner.2))
                .map(|x| (x + 0.0).to_bits())
                .collect();
            let i = *index.entry(key).or_insert_with(|| {
                corners.push(corner);
                corners.len() - 1
            });
            *slot = (p * q / (4.0 * s * s), i);
        }
        at.push(rung);
    }
    let g = constraints_at(point, &corners);
    let d = [0, 1, 2].map(|k| {
        let terms: Vec<(f64, &Constraint)> = at[k].iter().map(|&(w, i)| (w, &g[i])).collect();
        Constraint::combined(&terms)
    });
    Second { h, d }
}

/// The first central difference of g along the unit Cartesian direction
/// `a` at `point`, at h and 2h: zero to the CP columns' residuals and the
/// stencil's truncation, the path being the CP path (g_A + g_x x^A = 0).
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn first(point: &Point, a: &[f64], h: f64) -> [Constraint; 2] {
    let x = point.along(a);
    let at = |s: f64| {
        let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
        (scale(a), scale(&x.kappa), scale(&x.c_dot))
    };
    let g = constraints_at(point, &[at(h), at(-h), at(2.0 * h), at(-2.0 * h)]);
    [(0, h), (2, 2.0 * h)].map(|(i, s)| {
        let w = 0.5 / s;
        Constraint::combined(&[(w, &g[i]), (-w, &g[i + 1])])
    })
}

/// One contracted multiplier term, or a sum of them (the module's "The
/// term"), each array its two shares, g_cas's then f's.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Term {
    /// The ladder, ⟨λ, D(k h)⟩ at k in [`RUNGS`].
    pub ladder: [[f64; 3]; 2],
    /// One evaluation's rounding on the contraction, over h².
    pub rounding: [f64; 2],
    /// The multipliers' bars through |R_ab g|.
    pub propagated: [f64; 2],
}

impl Term {
    /// The sum of two terms (eq. cubic's sum over the pairings).
    pub(crate) fn plus(&self, other: &Self) -> Self {
        let mut out = *self;
        for s in 0..2 {
            for k in 0..3 {
                out.ladder[s][k] += other.ladder[s][k];
            }
            out.rounding[s] += other.rounding[s];
            out.propagated[s] += other.propagated[s];
        }
        out
    }

    /// `share`'s R(h) and its error bar (the module's "The term"); share 2
    /// is the two shares' sum.
    // Kept: one scalar whose rounding is already over h², its weight 1.5,
    // not fd::Ladder's 17/12, and the propagated bars added.
    pub(crate) fn richardson(&self, share: usize) -> (f64, f64) {
        let (ladder, rounding, propagated) = self.of(share);
        let [d1, d2, d4] = ladder;
        let (r1, r2) = (extrapolated(d1, d2), extrapolated(d2, d4));
        (r1, (r1 - r2).abs() + 1.5 * rounding + propagated)
    }

    /// `share`'s ladder ratio (D(2h) − D(4h)) / (D(h) − D(2h)), and whether
    /// its spread |D(h) − D(2h)| is past ten times its rounding, 1.25 σ / h²,
    /// so that the ratio shows the stencil's order.
    // Kept: a (ratio, resolved) pair at 12.5 rounding, not fd::Ladder's
    // 10 · (1.25 σ / h²) and its Err.
    pub(crate) fn ratio(&self, share: usize) -> (f64, bool) {
        let (ladder, rounding, _) = self.of(share);
        let [d1, d2, d4] = ladder;
        (
            (d2 - d4) / (d1 - d2),
            (d1 - d2).abs() > 10.0 * 1.25 * rounding,
        )
    }

    fn of(&self, share: usize) -> ([f64; 3], f64, f64) {
        match share {
            0 | 1 => (
                self.ladder[share],
                self.rounding[share],
                self.propagated[share],
            ),
            _ => (
                [0, 1, 2].map(|k| self.ladder[0][k] + self.ladder[1][k]),
                self.rounding[0] + self.rounding[1],
                self.propagated[0] + self.propagated[1],
            ),
        }
    }
}

impl Second {
    /// ⟨λ, D_ab g⟩ at the fixed multipliers `l`, the bars `bars` propagated
    /// through |R_ab g| where given.
    pub(crate) fn term(&self, l: &Multipliers<'_>, bars: Option<&Multipliers<'_>>) -> Term {
        let shares = self.d.clone().map(|d| d.shares(l));
        let sigma = self.d[0].rounding;
        let over = sigma / (self.h * self.h);
        let richardson = Constraint::combined(&[(4.0 / 3.0, &self.d[0]), (-1.0 / 3.0, &self.d[1])]);
        Term {
            ladder: [0, 1].map(|s| shares.map(|v| v[s])),
            rounding: [
                over * (one_norm(l.z_o) + one_norm(l.z_c)),
                over * one_norm(l.zc),
            ],
            propagated: bars.map_or([0.0; 2], |b| richardson.propagated(b)),
        }
    }
}

/// λ·D_ab g at the fixed multipliers `l` along the unit Cartesian
/// directions `(a, b)`, its ladder from h ([`second`], [`Second::term`]).
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn multiplier_term(
    point: &Point,
    (a, b): (&[f64], &[f64]),
    l: &Multipliers<'_>,
    h: f64,
) -> Term {
    second(point, (a, b), h).term(l, None)
}

/// The plan's extra: C′ (`n_ao × n_mo`) and the unit root c′.
pub(crate) type Corner = (Vec<f64>, Vec<f64>);

/// The probe's buffers on gpu0.
struct Bufs {
    c: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

pub(crate) struct ProbeOutput {
    cas: Cas,
    bufs: Bufs,
    pub(crate) got: Mutex<Option<Constraint>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Probe;

impl Bufs {
    /// g at the orbitals `c` and the unit root `root` (the module's doc).
    fn constraint<E>(
        &mut self,
        s: &Shared<E>,
        manager: &fb_integrals::df_eri::EriManager,
        held: &mut Held<'_>,
        p: &mut water::Point<'_, '_, '_>,
        (c, root): (&[f64], &[f64]),
    ) -> Result<Constraint> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let (dim, count) = (s.dim(), s.count());
        upload(held, &mut self.host, c, &mut self.c)?;
        upload(held, &mut self.host, root, &mut self.vector)?;
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            &[1.0],
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.scratch,
        )?;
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
            (p.h_ao, part(&self.c, 0, n * m), m),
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
        let (e_cas, end) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, part(&self.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        self.host = Some(end);
        let orbital = download(held, &mut self.host, &self.matrices[3], count)?;
        let f_i = download(held, &mut self.host, &self.matrices[0], m * m)?;
        let f_a = download(held, &mut self.host, &self.matrices[1], m * m)?;
        let h_eff = download(held, &mut self.host, &self.integrals[0], a * a)?;
        let eri = download(held, &mut self.host, &self.integrals[1], a.pow(4))?;
        let end = self.host.take().expect("the host end is home");
        let end = (p.spare)
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
            .sync()?;
        self.host = Some(end);
        p.spare.apply(
            held.gpu(0),
            p.sets.0,
            p.sets.1,
            CiLayout::Full,
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.sigma, 0, dim),
            &mut self.scratch,
        )?;
        let h_c = download(held, &mut self.host, &self.sigma, dim)?;
        let energy = dot(&h_c, root);
        let ci = (h_c.iter().zip(root))
            .map(|(h, c)| 2.0 * (h - energy * c))
            .collect();
        let f: Vec<f64> = f_i.iter().zip(&f_a).map(|(i, a)| i + a).collect();
        let scale = f.iter().fold(e_cas.abs(), |l, x| l.max(x.abs()));
        Ok(Constraint {
            orbital,
            ci,
            f,
            rounding: s.dims.n_aux as f64 * (f64::EPSILON / 2.0) * scale,
            energy,
        })
    }
}

impl Step<Run<ProbeOutput, Corner>> for Probe {
    const NAME: &'static str = "multiplier";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Corner>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Corner>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Corner>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Corner>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Corner>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (n, m, a) = (s.dims.n_ao, w.n_mo, w.n_act);
        let (dim, count) = (s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let scratch = rdm::scratch_len(a, dim).max(sizing.scratch_len(CiLayout::Full));
        let host = [n * m, m * m, dim, count, a.pow(4), sizing.staging_len()]
            .into_iter()
            .max()
            .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            cas,
            bufs: Bufs {
                c: dev(n * m),
                vector: dev(dim),
                sigma: dev(dim),
                gamma: dev(a * a),
                gamma2: dev(a.pow(4)),
                integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
                matrices: [m * m, m * m, m * m, count].map(dev),
                fock_scratch: dev(fock::scratch_len(n, m, a)),
                scratch: dev(scratch),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Corner>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let ProbeOutput { cas, bufs, got } = out;
        let (c, root) = &s.extra;
        let g = cas.run(s, manager, held, lease, |held, mut p| {
            bufs.constraint(s, manager, held, &mut p, (c, root))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(g);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Corner>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Corner>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `u`ᵀ `matrix` `v` over the `n × n` row-major `matrix`.
pub(crate) fn bilinear(matrix: &[f64], (u, v): (&[f64], &[f64])) -> f64 {
    let n = u.len();
    (0..n)
        .map(|i| u[i] * (0..n).map(|j| matrix[i * n + j] * v[j]).sum::<f64>())
        .sum()
}

/// Σ_{p>q} A_pq B_pq over two antisymmetric `m × m` matrices.
pub(crate) fn inner(a: &[f64], b: &[f64], m: usize) -> f64 {
    let mut v = 0.0;
    for q in 0..m {
        for p in q + 1..m {
            v += a[p + m * q] * b[p + m * q];
        }
    }
    v
}

/// x y − y x over `m × m` column-major matrices.
pub(crate) fn commutator(x: &[f64], y: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for j in 0..m {
        for i in 0..m {
            out[i + m * j] = (0..m)
                .map(|r| x[i + m * r] * y[r + m * j] - y[i + m * r] * x[r + m * j])
                .sum();
        }
    }
    out
}

/// λ^d and its bar along the Cartesian direction `d`, owned.
pub(crate) struct Along {
    pub z_o: Vec<f64>,
    pub z_c: Vec<f64>,
    pub zc: Vec<f64>,
    pub bar: [Vec<f64>; 3],
}

impl Along {
    pub(crate) fn value(&self) -> Multipliers<'_> {
        Multipliers {
            z_o: &self.z_o,
            z_c: &self.z_c,
            zc: &self.zc,
        }
    }

    pub(crate) fn bar(&self) -> Multipliers<'_> {
        Multipliers {
            z_o: &self.bar[0],
            z_c: &self.bar[1],
            zc: &self.bar[2],
        }
    }
}

/// The pairs the triples take, each once, as index pairs i ≤ j.
pub(crate) fn pairs() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for [i, j, k] in TRIPLES {
        for pair in [(i, j), (j, k), (i, k)] {
            let pair = (pair.0.min(pair.1), pair.0.max(pair.1));
            if !out.contains(&pair) {
                out.push(pair);
            }
        }
    }
    out
}
