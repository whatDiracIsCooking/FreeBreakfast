//! The NEVPT2 cubic harness's SA-3 QD point at fixed unequal weights
//! (`docs/nevpt2_cubic.md`, "A QD state", "The one parametrization at
//! third order"), the one every `qd_unequal_*` set reads.
//!
//! - **The case**: [`H2CO`], the skew H₂CO of `qd_nevpt2.json`, C₁,
//!   CAS(4,3), the SA-3 at [`UNEQUAL`], `casscf_nac.json`'s
//!   `h2co_skew_ccpvdz_sa3_unequal`'s weights, every pair rotating (Θ a
//!   pair each, no equal-weight θ).
//! - **The point** ([`Point::on`]): the SA-3 DF-CASSCF solved in the run
//!   from the case's committed start by [`water::Sa`] at the weights to
//!   [`water::SA_POINT_TOL_GRAD`], the roots the solver's own lowest, the
//!   core and the virtuals canonical over f^SA, in `reference_point`'s
//!   gauge ([`GAUGE`]), the Schwarz screen off (`water::run_on`'s
//!   manager); there the CP columns x^A over x = (κ_nr, {ξ_r}, Θ, κ_oo)
//!   and the total tangents t_A of every Cartesian coordinate
//!   ([`Physical::sa`], `qd_tangents`).
//! - **The one parametrization** ([`Point::inputs_at`]): the one-root
//!   point's orbitals and B ([`Case::moved`]), and the roots by the root
//!   set's exponential, c_r(K) = e^𝒦 c_r, 𝒦 = Σ_r (ξ_r c_rᵀ − c_r ξ_rᵀ) +
//!   Σ_{r<s} θ_sr (c_s c_rᵀ − c_r c_sᵀ) (eq. ci3 over the roots), ξ_r the
//!   part of ċ_r off every root and θ_sr = c_s · ċ_r, antisymmetrized.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};

use super::super::super::reference_point::{self, GAUGE, Inputs as Responses, Physical, Tangent};
use super::super::super::rotated;
use super::super::super::water::{self, Cas, EriS, Run, Sa, Shared, Water};
use super::super::point::{Case, H2CO, Inputs};

/// The fixed unequal weights.
pub const UNEQUAL: [f64; 3] = [0.5, 0.3, 0.2];

/// The point (the module's doc), on the host.
pub struct Point {
    pub case: &'static Case,
    pub weights: Vec<f64>,
    /// R₀, the sizes, C₀ the canonical orbitals in the gauge (`n_ao ×
    /// n_mo`), h_AO and V_nn.
    pub water: Water,
    /// The roots, unit and orthonormal over the full layout's
    /// determinants, root r's at `r dim`.
    pub roots: Vec<f64>,
    /// h_MO (`n_mo²`) and B_MO (`n_aux n_mo²`, `[p][q][Q]`) at C₀.
    pub h_mo: Vec<f64>,
    pub b_mo: Vec<f64>,
    /// The roots' energies, V_nn included, and the solve's ‖g_SA‖ over
    /// the packed pairs.
    pub energies: Vec<f64>,
    pub gradient_norm: f64,
    /// The CP columns x^A and the derivative's MO integrals, every
    /// Cartesian coordinate's.
    pub responses: Responses,
    /// t_A, every Cartesian coordinate's, coordinate `3 A + k` at block
    /// `3 A + k` of each stack, ċ every root's.
    pub tangents: Tangent,
    /// f^SA at C₀, `n_mo²` column-major.
    pub f_sa: Vec<f64>,
}

impl Point {
    /// The point at `case` and `weights`: one plan, the manager's step and
    /// a probe (the module's doc).
    ///
    /// # Panics
    /// If the plan fails, the solve or the CP solve among it.
    pub fn on(case: &'static Case, weights: &[f64]) -> Point {
        let plan = water::run_on(case.water(), case.bases, Probe, weights.to_vec());
        let got =
            (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
        let mut water = case.water();
        water.c = got.c;
        Point {
            case,
            weights: weights.to_vec(),
            water,
            roots: got.roots,
            h_mo: got.h_mo,
            b_mo: got.b_mo,
            energies: got.energies,
            gradient_norm: got.gradient_norm,
            responses: got.responses,
            tangents: got.tangents,
            f_sa: got.f_sa,
        }
    }

    /// The point at [`H2CO`] and [`UNEQUAL`].
    ///
    /// # Panics
    /// [`Point::on`]'s.
    pub fn unequal() -> Point {
        Point::on(&H2CO, &UNEQUAL)
    }

    /// The `3 n_atom` Cartesian coordinates.
    pub fn coordinates(&self) -> usize {
        3 * self.water.molecule.natoms() as usize
    }

    /// Along the Cartesian direction `d`: x^d's total κ and ċ, and t_d
    /// ([`Tangent::along`]).
    pub fn along(&self, d: &[f64]) -> Tangent {
        self.tangents.along(d)
    }

    /// The inputs at R₀ + `r` (bohr, `3 A + k`) and the parameters
    /// `(kappa, c_dot)` (the module's "The one parametrization"), `c_dot`
    /// every root's and the inputs' `root` the roots: one plan at R for B.
    ///
    /// # Panics
    /// If the plan fails.
    pub fn inputs_at(&self, r: &[f64], (kappa, c_dot): (&[f64], &[f64])) -> Inputs {
        let moved = self.case.moved(&self.water, r, kappa);
        let nr = self.weights.len();
        let dim = self.roots.len() / nr;
        let root = |v: &[f64], r: usize| v[r * dim..(r + 1) * dim].to_vec();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let c: Vec<Vec<f64>> = (0..nr).map(|r| root(&self.roots, r)).collect();
        let d: Vec<Vec<f64>> = (0..nr).map(|r| root(c_dot, r)).collect();

        // 𝒦, `dim × dim` column-major: ξ_r = ċ_r − Σ_s c_s (c_s · ċ_r),
        // θ_sr = ½ (c_s · ċ_r − c_r · ċ_s).
        let mut k = vec![0.0; dim * dim];
        let mut add = |x: &[f64], y: &[f64], scale: f64| {
            for j in 0..dim {
                for i in 0..dim {
                    k[i + dim * j] += scale * x[i] * y[j];
                }
            }
        };
        for r in 0..nr {
            let mut xi = d[r].clone();
            for cs in &c {
                let along = dot(cs, &d[r]);
                xi.iter_mut().zip(cs).for_each(|(x, c)| *x -= along * c);
            }
            add(&xi, &c[r], 1.0);
            add(&c[r], &xi, -1.0);
            for s in 0..nr {
                let theta = 0.5 * (dot(&c[s], &d[r]) - dot(&c[r], &d[s]));
                add(&c[s], &c[r], theta);
            }
        }

        // e^𝒦 C = (Cᵀ e^−𝒦)ᵀ, Cᵀ `nr × dim` column-major.
        let ct: Vec<f64> = (0..nr * dim)
            .map(|at| self.roots[(at % nr) * dim + at / nr])
            .collect();
        let turned = rotated(&ct, nr, dim, &k, -1.0);
        let roots = (0..nr * dim)
            .map(|at| turned[at / dim + nr * (at % dim)])
            .collect();
        Inputs {
            root: roots,
            ..moved
        }
    }
}

/// What the probe reads off the point, on the host.
struct Got {
    c: Vec<f64>,
    roots: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    energies: Vec<f64>,
    gradient_norm: f64,
    responses: Responses,
    tangents: Tangent,
    f_sa: Vec<f64>,
}

struct ProbeOutput {
    sa: Sa,
    physical: Physical,
    got: std::sync::Mutex<Option<Got>>,
}

/// The point's probe, at the weights its extra holds.
#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Vec<f64>>> for Probe {
    const NAME: &'static str = "qd_point";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Vec<f64>>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Vec<f64>>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Vec<f64>>,
        _: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Vec<f64>>, Self>,
    ) {
        let (device, pinned) = [Cas::demands(s), reference_point::least(s)]
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Vec<f64>>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let physical = Physical::sa(s, budget, (&mut device, &mut pinned), s.extra.len())?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            physical,
            got: std::sync::Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Vec<f64>>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let n3 = 3 * s.water.molecule.natoms() as usize;
        let len = s.extra.len() * s.dim();
        let ProbeOutput { sa, physical, got } = out;
        let mut scratch = lease.device(0, physical.scratch());
        let point = sa.run(s, manager, held, lease, |held, mut p| {
            let responses = physical.run(s, manager, held, lease, &mut p)?;
            let identity: Vec<Vec<f64>> = (0..n3)
                .map(|x| (0..n3).map(|y| f64::from(u8::from(x == y))).collect())
                .collect();
            let tangents = physical.along(s, held, &p, &responses, &identity, &mut scratch)?;
            let end = p.staging.take().expect("the staging is home");
            let end = (held.gpu(0).stream())
                .download(end, &part(&p.roots, 0, len))?
                .sync()?;
            let roots = end[..len].to_vec();
            *p.staging = Some(end);
            Ok(Got {
                c: p.host_c.to_vec(),
                roots,
                h_mo: p.host_h.to_vec(),
                b_mo: p.host_b.to_vec(),
                energies: p.energies.clone(),
                gradient_norm: p.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
                responses,
                tangents,
                f_sa: p.f_sa.clone(),
            })
        })?;
        *got.get_mut().expect("unpoisoned") = Some(point);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Vec<f64>>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Vec<f64>>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
