//! The CASPT2 gradient's converged CASSCF points (`docs/caspt2_gradient.md`,
//! "The Lagrangians"), which every piece that relies on stationarity is
//! tested at, and the entry from a method's Lagrangian at one to a nuclear
//! gradient ("The derivative pass" of `docs/nevpt2_gradient.md`).
//!
//! - **The references** ([`REFERENCES`]): [`ONE_ROOT`], the skew water,
//!   CAS(4,4), cc-pVDZ; the skew H₂CO, C₁, CAS(4,3), cc-pVDZ, its SA-3 at
//!   equal weights ([`EQUAL`]), at (0.5, 0.3, 0.2) ([`UNEQUAL`]) and at
//!   dynamic ones, β = 3 ([`DYNAMIC`]); and the skew water cation's SA-3 of
//!   doublets, CAS(5,4), STO-3G ([`DOUBLET`]). Each is a case of the NEVPT2
//!   cubic's harness (`nevpt2_cubic::point::Case`) at its own committed
//!   start in `nevpt2_points/`; all over cc-pVDZ-JKFIT.
//! - **The averages' XMS states take the real shift** ([`SHIFT`]). Unshifted,
//!   the H₂CO's third state has a Si denominator near zero, -3.0e-3 hartree
//!   at equal weights, which the solve refuses as an intruder, and 9.2e-3
//!   and 2.2e-2 in magnitude at the unequal and the dynamic ones; every
//!   root's own, at least 0.17 from zero, needs none.
//! - **A point** ([`Point::of`]): [`water::Sa`]'s from that start to
//!   [`water::SA_POINT_TOL_GRAD`], in `reference_point`'s gauge, so in the
//!   CASSCF's canonical frame (the core and the virtuals over f^SA, the
//!   active orbitals the solve's); built once a process, on the host alone.
//! - **At a point on gpu0** ([`run`]): the same solve handed to a
//!   [`Method`] as [`water::SaPoint`], with H̃ and the manager a Z-vector
//!   takes; and each [`Adjoint`] the method leaves taken to its nuclear
//!   gradient by `point_lagrangian`'s `pass` and `sum`, NEVPT2's and
//!   CASPT2's alike. A method that leaves none runs no pass.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::marker::PhantomData;
use std::sync::{Mutex, OnceLock};

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::gradient::{self, MoAdjoint};
use fb_mrpt::caspt2::Space;
use fb_mrpt::integrals::Counts;

use super::nevpt2_cubic::point::{Case, H2CO, WATER};
use super::nevpt2_cubic::qd::point::{DOUBLET_SA3, DYNAMIC as BETA, EQUAL as THIRDS, UNEQUAL as W};
use super::nevpt2_reference_point::GAUGE;
use super::nevpt2_water::{self as water, Cas, EriS, Run, Sa, SaPoint, Shared, Water};
use super::pass::download_part;
use super::point_lagrangian;

/// The real shift an average's XMS states are taken at, hartree (the
/// module's doc).
pub(crate) const SHIFT: f64 = 0.2;

/// A converged CASSCF: its case, its weights and, at dynamic weights, their
/// β (Eh⁻¹), the weights then counting the roots alone.
pub(crate) struct Reference {
    pub name: &'static str,
    pub case: Case,
    pub weights: &'static [f64],
    pub beta: Option<f64>,
}

/// The one-root CASSCF.
pub(crate) static ONE_ROOT: Reference = Reference {
    name: "one_root",
    case: WATER,
    weights: &[1.0],
    beta: None,
};
/// The SA-3 at equal weights.
pub(crate) static EQUAL: Reference = Reference {
    name: "sa3_equal",
    case: Case {
        start: "nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.3333-0.3333-0.3333",
        ..H2CO
    },
    weights: &THIRDS,
    beta: None,
};
/// The SA-3 at (0.5, 0.3, 0.2).
pub(crate) static UNEQUAL: Reference = Reference {
    name: "sa3_unequal",
    case: H2CO,
    weights: &W,
    beta: None,
};
/// The SA-3 at dynamic weights, β = 3.
pub(crate) static DYNAMIC: Reference = Reference {
    name: "sa3_dynamic",
    case: Case {
        start: "nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_roots3_beta3",
        ..H2CO
    },
    weights: &THIRDS,
    beta: Some(BETA),
};
/// The doublets' SA-3 at equal weights.
pub(crate) static DOUBLET: Reference = Reference {
    name: "doublet_sa3",
    case: DOUBLET_SA3,
    weights: &THIRDS,
    beta: None,
};
/// Every reference; [`Point::of`] keeps a point for each.
pub(crate) static REFERENCES: [&Reference; 5] = [&ONE_ROOT, &EQUAL, &UNEQUAL, &DYNAMIC, &DOUBLET];

/// A reference's point (the module's doc), on the host.
pub(crate) struct Point {
    pub reference: &'static Reference,
    /// The molecule, the sizes, C the canonical orbitals (`n_ao × n_mo`),
    /// h_AO and V_nn.
    pub water: Water,
    /// The orbitals and the fit's functions, no core frozen.
    pub space: Space,
    /// The α and the β strings.
    pub sets: (StringSet, StringSet),
    /// w, at dynamic weights w(E) of `energies`, and W′ = ∂w_r/∂E_s
    /// (`r + n s`, Eh⁻¹), zero at fixed weights.
    pub weights: Vec<f64>,
    pub weights_jacobian: Vec<f64>,
    /// The roots' energies, V_nn included.
    pub energies: Vec<f64>,
    /// The roots side by side in the full layout, orthonormal.
    pub roots: Vec<f64>,
    /// h (`n_mo²`) and B (`[p][q][Q]`) over every orbital.
    pub h: Vec<f64>,
    pub b: Vec<f64>,
    /// f^SA, `n_mo²` column-major.
    pub f_sa: Vec<f64>,
    /// The CASSCF's orbital gradient over the packed pairs.
    pub gradient: Vec<f64>,
}

impl Point {
    /// `reference`'s point, solved by the process's first call.
    ///
    /// # Panics
    /// If the plan fails, the solve past its tolerance among it, or
    /// `reference` is not one of [`REFERENCES`].
    pub(crate) fn of(reference: &'static Reference) -> &'static Self {
        static POINTS: [OnceLock<Point>; REFERENCES.len()] =
            [const { OnceLock::new() }; REFERENCES.len()];
        let at = (REFERENCES.iter())
            .position(|r| std::ptr::eq(*r, reference))
            .expect("one of REFERENCES");
        POINTS[at].get_or_init(|| run(reference, Read).1)
    }

    /// Root `r`'s CI vector.
    pub(crate) fn root(&self, r: usize) -> &[f64] {
        let dim = self.roots.len() / self.energies.len();
        &self.roots[r * dim..(r + 1) * dim]
    }

    /// ‖g_SA‖ over the packed pairs.
    pub(crate) fn gradient_norm(&self) -> f64 {
        self.gradient.iter().map(|g| g * g).sum::<f64>().sqrt()
    }
}

/// What a Lagrangian over n roots leaves for the derivative pass
/// (`gradient::Tenants::with_adjoint`'s inputs).
#[derive(Clone)]
pub(crate) struct Adjoint {
    /// The mix, a root each, and ζ's pair matrix (`n²`), none without ζ.
    pub mix: Vec<f64>,
    pub pairs: Option<Vec<f64>>,
    /// Z over the packed pairs, z every root's side by side in the full
    /// layout, and Θ over every pair r < s.
    pub z_o: Vec<f64>,
    pub z_c: Vec<f64>,
    pub theta: Vec<f64>,
    /// The extra MO adjoint: h̄ (`n_mo²`), Λ (`n_aux n_mo²`, B's layout)
    /// and X (`n_mo²`).
    pub h_bar: Vec<f64>,
    pub lambda: Vec<f64>,
    pub x: Vec<f64>,
}

/// What a method's body reads beside the point: the bus's, its
/// [`Ask::method`] in `shared.extra`, and the manager.
pub(crate) struct On<'v, M> {
    pub shared: &'v Shared<Ask<M>>,
    pub manager: &'v EriManager,
}

/// What runs at a point: its tenants and buffers, then its body, the
/// adjoints it leaves and what else it reports.
pub(crate) trait Method: Send + Sync + Sized + 'static {
    /// Its tenants, laid out once.
    type Tenants: Send + Sync + 'static;
    /// What it reports beside its adjoints.
    type Report: Send + 'static;

    /// The bytes (device, pinned) a GPU its own manager calls take, past the
    /// point's and the pass's.
    fn demands(_: &Shared<Ask<Self>>, _gpus: usize) -> (usize, usize) {
        (0, 0)
    }

    /// Its tenants after what `device` and `pinned` hold, its buffers from
    /// `budget`.
    ///
    /// # Errors
    /// Its sizing's.
    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Self::Tenants>;

    /// Its body at `p`.
    ///
    /// # Errors
    /// Its own.
    fn body(
        tenants: &mut Self::Tenants,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Self::Report)>;
}

/// `method` at `reference`'s point, in one plan: the nuclear gradient of
/// each adjoint it leaves, in its order (`n_atom × 3`, hartree/bohr), and
/// its report.
///
/// # Panics
/// If the plan fails, the solve past its tolerance or the method among it.
pub(crate) fn run<M: Method>(reference: &'static Reference, method: M) -> Answer<M> {
    let plan = water::run_on(
        reference.case.water(),
        reference.case.bases,
        Probe::<M>(PhantomData),
        Ask { reference, method },
    );
    let got = &plan.output(Probe::<M>(PhantomData)).got;
    let got = got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// A gradient an adjoint, and the method's report.
type Answer<M> = (Vec<Vec<f64>>, <M as Method>::Report);

/// The bus's extra: the reference and the method.
pub(crate) struct Ask<M> {
    pub reference: &'static Reference,
    pub method: M,
}

/// [`Point::of`]'s method: the point read onto the host.
struct Read;

impl Method for Read {
    type Tenants = ();
    type Report = Point;

    fn lay_out(
        _: &Shared<Ask<Self>>,
        _: &Budget<'_>,
        _: &mut Layout,
        _: &mut Layout,
    ) -> Result<()> {
        Ok(())
    }

    fn body(
        (): &mut (),
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        _: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Point)> {
        let s = on.shared;
        let reference = s.extra.reference;
        let w = &s.water;
        let n = p.energies.len();
        let set = |electrons| StringSet::new(w.n_act, electrons);
        let mut water = reference.case.water();
        water.c = p.host_c.to_vec();
        let weights_jacobian = match reference.beta {
            Some(beta) => DynamicWeights::new(beta)?.jacobian(&p.energies),
            None => vec![0.0; n * n],
        };
        let point = Point {
            reference,
            water,
            space: Space {
                counts: Counts {
                    aux: s.dims.n_aux,
                    core: w.n_core,
                    act: w.n_act,
                    virt: w.n_mo - w.n_core - w.n_act,
                },
                frozen: 0,
            },
            sets: (set(w.electrons.0)?, set(w.electrons.1)?),
            weights: p.weights.to_vec(),
            weights_jacobian,
            energies: p.energies.clone(),
            roots: download_part(held, p.staging, &p.roots, n * s.dim())?,
            h: p.host_h.to_vec(),
            b: p.host_b.to_vec(),
            f_sa: p.f_sa.clone(),
            gradient: p.gradient.clone(),
        };
        Ok((Vec::new(), point))
    }
}

/// The step: the point, the method, then a pass and a sum an adjoint.
struct Probe<M>(PhantomData<fn() -> M>);

impl<M> Clone for Probe<M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for Probe<M> {}

struct Output<M: Method> {
    pass: Option<gradient::Spans>,
    sa: Sa,
    tenants: M::Tenants,
    /// Z, z, D and W on gpu0.
    on_gpu: [DeviceBuf<f64>; 4],
    got: Mutex<Option<Answer<M>>>,
}

type Plan<M> = Run<Output<M>, Ask<M>>;

impl<M: Method> Step<Plan<M>> for Probe<M> {
    const NAME: &'static str = "caspt2_point";
    type Output = Output<M>;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Plan<M>) -> &Slot<Output<M>> {
        &bus.probe
    }

    fn placement(_: &Shared<Ask<M>>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Ask<M>>, gpus: usize, on: &mut Demands<'_, Plan<M>, Self>) {
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), gpus),
            M::demands(s, gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Ask<M>>, budget: &Budget<'_>) -> Result<Output<M>> {
        let w = &s.water;
        let (n, m, nc, a) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act);
        let reference = s.extra.reference;
        let roots = reference.weights.len();
        gradient::adjoint_fits(
            &s.dims,
            &s.aux,
            (nc + a, m),
            budget.gpus(),
            (None, u64::MAX),
            1,
        )?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let pass = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, nc, a),
            (roots, s.dim()),
            1,
        );
        let (d, p) = pass.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let mut sa = Sa::new(s, budget, (&mut device, &mut pinned), reference.weights)?
            .started_at(w.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        if let Some(beta) = reference.beta {
            sa = sa.dynamic(DynamicWeights::new(beta)?);
        }
        let tenants = M::lay_out(s, budget, &mut device, &mut pinned)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        super::lock_eri_and_every_gpu(budget);
        Ok(Output {
            pass: Some(pass),
            sa,
            tenants,
            on_gpu: [s.count(), roots * s.dim(), n * n, n * n].map(|len| budget.device(0, len)),
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut Output<M>,
        view: &View<'_, Plan<M>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let w = &s.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let Output {
            pass,
            sa,
            tenants,
            on_gpu,
            got,
        } = out;
        let on = On { shared: s, manager };
        let mut passing = pass.take().expect("laid out once").carve(lease)?;
        let answer = sa.run(s, manager, held, lease, |held, mut p| {
            let (adjoints, report) = M::body(tenants, &on, held, lease, &mut p)?;
            let mut gradients = Vec::with_capacity(adjoints.len());
            for l in &adjoints {
                let [z_o, z_c, d, w_ao] = on_gpu;
                let passed = point_lagrangian::pass(
                    (manager, held),
                    &mut passing,
                    (&s.dims, &s.basis, &s.aux),
                    ((p.c, m), (nc, a)),
                    (p.sets, p.roots, p.weights),
                    (
                        part(&p.fock.inactive, 0, m * m),
                        p.ppaa_papa.0,
                        p.ppaa_papa.1,
                    ),
                    (
                        (&l.mix, l.pairs.as_deref()),
                        (&l.z_o, &l.z_c, &l.theta),
                        &MoAdjoint {
                            h_bar: &l.h_bar,
                            lambda: ([None, None], &l.lambda),
                            x: &l.x,
                        },
                    ),
                    [z_o, z_c, d, w_ao],
                    p.staging,
                )?;
                gradients.push(point_lagrangian::sum(
                    (&s.basis, &s.aux, &w.molecule),
                    &passed,
                ));
            }
            Ok((gradients, report))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(answer);
        Ok(())
    }

    fn load(
        _: &mut Output<M>,
        _: &View<'_, Plan<M>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", <Self as Step<Plan<M>>>::NAME)
    }

    fn write(
        _: &Output<M>,
        _: &View<'_, Plan<M>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}
