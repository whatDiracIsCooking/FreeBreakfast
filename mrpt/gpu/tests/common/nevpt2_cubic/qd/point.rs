//! The NEVPT2 cubic harness's SA-3 QD points (`docs/nevpt2_cubic.md`, "A
//! QD state", "The one parametrization at third order", "Dynamic
//! weights"): at fixed weights the unequal one every `qd_unequal_*` set
//! reads and the equal one every `qd_equal_*` set reads, and at dynamic
//! weights the one every `qd_dynamic_*` set reads; at the doublet the SA-3
//! of doublets every `qd_doublet_*` set reads.
//!
//! - **The case**: [`H2CO`], the skew H₂CO of `qd_nevpt2.json`, C₁,
//!   CAS(4,3), the SA-3 at [`UNEQUAL`], `casscf_nac.json`'s
//!   `h2co_skew_ccpvdz_sa3_unequal`'s weights, every pair rotating (Θ a
//!   pair each, no equal-weight θ), or at [`EQUAL`], every pair an equal
//!   one: no Θ, θ_sr the CP columns' rotation of each pair (`qd_tangents`'
//!   block over the diagonal E_r − E_s, in ċ_r = ξ_r + Σ_s θ_sr c_s), and
//!   ζ_sr each pair's multiplier. Or at [`DYNAMIC`]'s β
//!   ([`Point::dynamic`]), the weights moving with the roots' energies, ω
//!   = w(E): the SA solved at its own dynamic weights
//!   ([`water::Sa::dynamic`]), every pair rotating and ζ zero. Or
//!   [`DOUBLET_SA3`] at [`EQUAL`] ([`Point::doublet`]): the skew water
//!   cation, Cs, its three lowest doublets, of two irreps, every pair an
//!   equal one.
//! - **The point** ([`Point::on`]): the SA-3 DF-CASSCF solved in the run
//!   from the case's committed start by [`water::Sa`] at the weights to
//!   [`water::SA_POINT_TOL_GRAD`], the roots the solver's own lowest, the
//!   core and the virtuals canonical over f^SA, in `reference_point`'s
//!   gauge ([`GAUGE`]), the Schwarz screen off (`water::run_on`'s
//!   manager); there the CP columns x^A over x = (κ_nr, {ξ_r}, Θ, κ_oo)
//!   and the total tangents t_A of every Cartesian coordinate
//!   ([`Physical::sa`], `qd_tangents`). At dynamic weights the columns
//!   are the dynamically weighted CP's ([`Physical::run_dynamic`], over
//!   each root's orbital gradient G at its one-hot weights,
//!   [`water::QdMoved::cas_gradient`], and its Z-vector by
//!   `fb_mcscf::dynamic_response` to [`TOLERANCE`]), and t_A carries the
//!   weights' slot ω^A = ẇ^A = W′ D_A E.
//! - **The QD state** ([`Qd`], SC's and PC's): H_eff = E δ + ½ (C + Cᵀ)
//!   by `Tenants::qd_forward` over the contraction's QD walk forward, PC's
//!   at [`PC_FLOOR`]; its vectors R (`qd::heff`), state P the state whose
//!   smallest gap |E_P − E_Q| is largest, and W^P = R_P R_Pᵀ
//!   (`lagrangian::state`).
//! - **Term (i)'s Lagrangian L[W^P]** (`docs/nevpt2_cubic.md`, "A QD
//!   state"): `Tenants::qd_lagrangian` (at dynamic weights
//!   `Tenants::qd_lagrangian_dynamic`, Woodbury's term over the roots' G
//!   and Z-vectors, μ_r = −b_r, and the mix v = ρ + q + u) at W^P over the
//!   walk backwards at
//!   the same floor, its multipliers (Z, {z_r}, Θ), z^c and the extra MO
//!   adjoint; L's terms at the point and PC's dropped counts by
//!   [`water::QdMoved`] at the floor; the Z-vector source's norm ‖(b_o,
//!   b_c, b_Θ)‖ (`nevpt2_qd_lagrangian_stationarity_device.rs`'s); and
//!   state P's QD-NEVPT2 nuclear gradient, `point_lagrangian::pass` at the
//!   Lagrangian's mix, Θ every pair and the adjoint, then `sum`.
//! - **L[W^P] at a moved point** ([`Point::lagrangian`]): `QdMoved` at
//!   R = R₀ + r over the bus's h_AO and V_nn there, the multipliers held,
//!   PC at [`PC_FLOOR`], a dropped count other than the point's refused;
//!   at dynamic weights `QdMoved::lagrangian_dynamic`, every weight read
//!   at w(E) of the roots' energies there.
//! - **The one parametrization** ([`Point::inputs_at`]): the one-root
//!   point's orbitals and B ([`Case::moved`]), and the roots by the root
//!   set's exponential ([`turned`]).
//! - **The coupled operator's products** ([`Point::on_with`]): at fixed
//!   equal weights, `RelaxedHessian::apply_coupled` of the point's H̃ on
//!   each given column (κ_nr over the packed pairs, then every root's CI
//!   part in the full layout), its orbital rows then every root's CI rows,
//!   unweighted, solving nothing: what a minimum's gate reads.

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
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::gradient::{self, MoAdjoint};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::{Spans, state};
use fb_mrpt::nevpt2::qd::{self, heff};
use fb_mrpt::nevpt2::qd_adjoint::QdBuilt;

use super::super::super::nevpt2_reference_point::{
    self as reference_point, GAUGE, Inputs as Responses, Physical, Tangent,
};
use super::super::super::nevpt2_water::{
    self as water, BATCH, Cas, Contraction, EriS, QdMoved, QdMultipliers, Run, Sa, Shared,
    TOLERANCE, Water,
};
use super::super::super::point_lagrangian;
use super::super::super::rotated;
use super::super::point::{self as one_root, Case, H2CO, Inputs, PC_FLOOR};

/// The SA-3 of doublets: [`one_root::DOUBLET`]'s skew water cation, from
/// `nevpt2_points/`' SA-3 solve of its DF-ROHF at equal weights, the tree's
/// own to |g| < 1e-11 (`nevpt2_open_shell_device`'s
/// `h2o_skew_cation_sto3g_sa3`).
pub(crate) const DOUBLET_SA3: Case = Case {
    start: "nevpt2_points/scf_water_cation_skew_sto3g_core2_cas4_3a2b_w0.3333-0.3333-0.3333",
    ..one_root::DOUBLET
};
/// The fixed unequal weights.
pub(crate) const UNEQUAL: [f64; 3] = [0.5, 0.3, 0.2];
/// The fixed equal weights.
pub(crate) const EQUAL: [f64; 3] = [1.0 / 3.0; 3];
/// The dynamic weights' β, Eh⁻¹ (`dynamic_weights_beta`).
pub(crate) const DYNAMIC: f64 = 3.0;
/// The contractions, in the order [`Point::qd`] holds them.
pub(crate) const CONTRACTIONS: [Contraction; 2] = [Contraction::Sc, Contraction::Pc];

/// One contraction's QD state and term (i)'s Lagrangian at the point (the
/// module's doc), on the host.
#[derive(Clone)]
pub(crate) struct Qd {
    pub contraction: Contraction,
    /// H_eff (`n²`, symmetric), its eigenvalues ascending, V_nn included,
    /// and its unit vectors R, the k-th at `k n`.
    pub h_eff: Vec<f64>,
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<f64>,
    /// State P and its smallest gap min_{Q≠P} |E_P − E_Q|.
    pub state: usize,
    pub gap: f64,
    /// W^P (`n²`).
    pub w: Vec<f64>,
    /// z^c (`n_mo²`), Z over the packed pairs, z every root's side by
    /// side, Θ a rotating pair each and ζ every pair r < s.
    pub zc: Vec<f64>,
    pub z_o: Vec<f64>,
    pub z_c: Vec<f64>,
    pub theta: Vec<f64>,
    pub zeta: Vec<f64>,
    /// The extra MO adjoint: h̄ (`n_mo²`), Λ (`n_aux n_mo²`) and X
    /// (`n_mo²`).
    pub h_bar: Vec<f64>,
    pub lambda: Vec<f64>,
    pub x: Vec<f64>,
    /// The derivative pass's mix, diag W^P (at dynamic weights v = ρ + q +
    /// u).
    pub mix: Vec<f64>,
    /// The Z-vector's unreduced residual, the products of H̃ it took, the
    /// gate's six blocks and τ (`QdLagrangian`'s).
    pub residual: f64,
    pub products: usize,
    pub asymmetry: [f64; 6],
    pub tau: f64,
    /// L's terms at the point (`QdTerms::all`'s order) and PC's dropped
    /// modes there, each root's eight classes (empty for SC).
    pub terms: [f64; 7],
    pub dropped: Vec<usize>,
    /// ‖(b_o, b_c, b_Θ)‖.
    pub norm: f64,
    /// State P's QD-NEVPT2 nuclear gradient, `n_atom × 3`.
    pub gradient: Vec<f64>,
}

impl Qd {
    /// The multipliers as [`water::QdMoved`] holds them.
    pub(crate) fn multipliers(&self) -> QdMultipliers<'_> {
        QdMultipliers {
            z_o: &self.z_o,
            z_c: &self.z_c,
            zc: &self.zc,
            theta: &self.theta,
            zeta: &self.zeta,
        }
    }
}

/// The point (the module's doc), on the host.
pub(crate) struct Point {
    pub case: &'static Case,
    /// The weights, at dynamic weights w(E) at the point, and the dynamic
    /// weights' function (none at fixed).
    pub weights: Vec<f64>,
    pub dynamic: Option<DynamicWeights>,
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
    /// [`CONTRACTIONS`]' QD states and Lagrangians.
    pub qd: [Qd; 2],
    /// At dynamic weights each of [`CONTRACTIONS`]' μ = −(p + a), the
    /// weights' multiplier its Lagrangian leaves (`docs/nevpt2_cubic.md`,
    /// "Dynamic weights"), a root each; empty at fixed.
    pub mu: [Vec<f64>; 2],
}

impl Point {
    /// The point at `case` and `weights`: one plan, the manager's step and
    /// a probe (the module's doc).
    ///
    /// # Panics
    /// If the plan fails, the solve, the CP solve or a Lagrangian among it.
    pub(crate) fn on(case: &'static Case, weights: &[f64]) -> Self {
        Self::weighted(case, weights, None, Vec::new()).0
    }

    /// [`Point::on`] and the coupled CASSCF operator's products on
    /// `columns` there (the module's "The coupled operator's products"),
    /// at equal weights.
    ///
    /// # Panics
    /// [`Point::on`]'s, a product's failure, and if a pair of `weights`
    /// rotates.
    pub(crate) fn on_with(
        case: &'static Case,
        weights: &[f64],
        columns: &[Vec<f64>],
    ) -> (Self, Vec<Vec<f64>>) {
        assert!(
            rotating_pairs(weights).all(|r| !r),
            "the products are taken at equal weights"
        );
        Self::weighted(case, weights, None, columns.to_vec())
    }

    /// The point at `case` and the dynamic weights at β = `beta` (Eh⁻¹)
    /// over three roots, solved on from the case's start ([`Point::on`]'s
    /// otherwise).
    ///
    /// # Panics
    /// [`Point::on`]'s, and for a β `DynamicWeights` refuses.
    pub(crate) fn on_dynamic(case: &'static Case, beta: f64) -> Self {
        let dynamic = DynamicWeights::new(beta).expect("a positive β");
        Self::weighted(case, &EQUAL, Some(dynamic), Vec::new()).0
    }

    fn weighted(
        case: &'static Case,
        weights: &[f64],
        dynamic: Option<DynamicWeights>,
        columns: Vec<Vec<f64>>,
    ) -> (Self, Vec<Vec<f64>>) {
        let extra = Weighting {
            weights: weights.to_vec(),
            dynamic,
            columns,
        };
        let plan = water::run_on(case.water(), case.bases, Probe, extra);
        let got =
            (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
        let mut water = case.water();
        water.c = got.c;
        let point = Self {
            case,
            weights: got.weights,
            dynamic,
            water,
            roots: got.roots,
            h_mo: got.h_mo,
            b_mo: got.b_mo,
            energies: got.energies,
            gradient_norm: got.gradient_norm,
            responses: got.responses,
            tangents: got.tangents,
            f_sa: got.f_sa,
            qd: got.qd,
            mu: got.mu,
        };
        (point, got.products)
    }

    /// The point at [`H2CO`] and [`UNEQUAL`].
    ///
    /// # Panics
    /// [`Point::on`]'s.
    pub(crate) fn unequal() -> Self {
        Self::on(&H2CO, &UNEQUAL)
    }

    /// The point at [`H2CO`] and [`EQUAL`].
    ///
    /// # Panics
    /// [`Point::on`]'s.
    pub(crate) fn equal() -> Self {
        Self::on(&H2CO, &EQUAL)
    }

    /// The point at [`DOUBLET_SA3`] and [`EQUAL`].
    ///
    /// # Panics
    /// [`Point::on`]'s.
    pub(crate) fn doublet() -> Self {
        Self::on(&DOUBLET_SA3, &EQUAL)
    }

    /// The point at [`H2CO`] and the dynamic weights at [`DYNAMIC`].
    ///
    /// # Panics
    /// [`Point::on_dynamic`]'s.
    pub(crate) fn dynamic() -> Self {
        Self::on_dynamic(&H2CO, DYNAMIC)
    }

    /// The `3 n_atom` Cartesian coordinates.
    pub(crate) fn coordinates(&self) -> usize {
        3 * self.water.molecule.natoms() as usize
    }

    /// Along the Cartesian direction `d`: x^d's total κ and ċ, and t_d
    /// ([`Tangent::along`]).
    pub(crate) fn along(&self, d: &[f64]) -> Tangent {
        self.tangents.along(d)
    }

    /// The inputs at R₀ + `r` (bohr, `3 A + k`) and the parameters
    /// `(kappa, c_dot)` (the module's "The one parametrization"), `c_dot`
    /// every root's and the inputs' `root` the roots: one plan at R for B.
    ///
    /// # Panics
    /// If the plan fails.
    pub(crate) fn inputs_at(&self, r: &[f64], (kappa, c_dot): (&[f64], &[f64])) -> Inputs {
        let moved = self.case.moved(&self.water, r, kappa);
        Inputs {
            root: turned(&self.roots, self.weights.len(), c_dot),
            ..moved
        }
    }

    /// The case at R₀ + `r` (bohr, `3 A + k`) with the orbitals `c`: the
    /// AO core Hamiltonian and V_nn there.
    pub(crate) fn water_at(&self, r: &[f64], c: Vec<f64>) -> Water {
        let w = &self.water;
        let atoms: Vec<Atom> = (w.molecule.atoms().iter().enumerate())
            .map(|(a, atom)| Atom {
                position: Double3 {
                    x: atom.position.x + r[3 * a],
                    y: atom.position.y + r[3 * a + 1],
                    z: atom.position.z + r[3 * a + 2],
                },
                ..*atom
            })
            .collect();
        let molecule = Molecule::new(atoms, w.molecule.charge(), w.molecule.multiplicity());
        self.case.water_at(molecule, c)
    }

    /// L[W^P]'s terms (`QdTerms::all`'s order) under `qd`'s contraction at
    /// R₀ + `r` (bohr, `3 A + k`), at each `(C′, roots)` of `at` (`n_ao ×
    /// n_mo` and every root's side by side), `qd`'s multipliers held: one
    /// plan at R, its SA solve there (from `at`'s first C′) for the bus's
    /// strings, h_AO and V_nn, none of its own point read.
    ///
    /// # Panics
    /// If the plan fails, or under PC a dropped count is not the point's.
    pub(crate) fn lagrangian(
        &self,
        qd: &Qd,
        r: &[f64],
        at: &[(Vec<f64>, Vec<f64>)],
    ) -> Vec<[f64; 7]> {
        let water = self.water_at(r, at[0].0.clone());
        let job = Job {
            weights: self.weights.clone(),
            dynamic: self.dynamic,
            contraction: qd.contraction,
            w: qd.w.clone(),
            multipliers: [&qd.z_o, &qd.z_c, &qd.zc, &qd.theta, &qd.zeta].map(Clone::clone),
            at: at.to_vec(),
        };
        let plan = water::run_on(water, self.case.bases, MovedProbe, job);
        let got = std::mem::take(&mut *plan.output(MovedProbe).got.lock().expect("unpoisoned"));
        for (k, (_, dropped)) in got.iter().enumerate() {
            assert_eq!(
                dropped, &qd.dropped,
                "the move {k}'s dropped counts are not the point's: the floor {PC_FLOOR:e} is not \
                 clear of a mode there"
            );
        }
        got.into_iter().map(|(terms, _)| terms).collect()
    }
}

/// e^𝒦 over `roots` (`n` side by side), 𝒦 = Σ_r (ξ_r c_rᵀ − c_r ξ_rᵀ) +
/// Σ_{r<s} θ_sr (c_s c_rᵀ − c_r c_sᵀ) (eq. ci3 over the roots), ξ_r =
/// ċ_r − Σ_s c_s (c_s · ċ_r) the part of `c_dot`'s root r off every root
/// and θ_sr = ½ (c_s · ċ_r − c_r · ċ_s).
pub(crate) fn turned(roots: &[f64], n: usize, c_dot: &[f64]) -> Vec<f64> {
    let dim = roots.len() / n;
    let root = |v: &[f64], r: usize| v[r * dim..(r + 1) * dim].to_vec();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let c: Vec<Vec<f64>> = (0..n).map(|r| root(roots, r)).collect();
    let d: Vec<Vec<f64>> = (0..n).map(|r| root(c_dot, r)).collect();

    // 𝒦, `dim × dim` column-major.
    let mut k = vec![0.0; dim * dim];
    let mut add = |x: &[f64], y: &[f64], scale: f64| {
        for j in 0..dim {
            for i in 0..dim {
                k[i + dim * j] += scale * x[i] * y[j];
            }
        }
    };
    for r in 0..n {
        let mut xi = d[r].clone();
        for cs in &c {
            let along = dot(cs, &d[r]);
            xi.iter_mut().zip(cs).for_each(|(x, c)| *x -= along * c);
        }
        add(&xi, &c[r], 1.0);
        add(&c[r], &xi, -1.0);
        for s in 0..n {
            let theta = 0.5 * (dot(&c[s], &d[r]) - dot(&c[r], &d[s]));
            add(&c[s], &c[r], theta);
        }
    }

    // e^𝒦 C = (Cᵀ e^−𝒦)ᵀ, Cᵀ `n × dim` column-major.
    let ct: Vec<f64> = (0..n * dim)
        .map(|at| roots[(at % n) * dim + at / n])
        .collect();
    let turned = rotated(&ct, n, dim, &k, -1.0);
    (0..n * dim)
        .map(|at| turned[at / dim + n * (at % dim)])
        .collect()
}

/// The state whose smallest gap to another is largest.
fn state_p(eigenvalues: &[f64]) -> usize {
    let smallest = |k: usize| {
        (eigenvalues.iter().enumerate())
            .filter(|&(q, _)| q != k)
            .fold(f64::INFINITY, |l, (_, e)| l.min((eigenvalues[k] - e).abs()))
    };
    (0..eigenvalues.len())
        .max_by(|&a, &b| smallest(a).total_cmp(&smallest(b)))
        .expect("a state")
}

/// The QD walk forward over `built`: the couplings' totals C_MN (`M n +
/// N`) and, for PC at [`PC_FLOOR`], each root's eight classes' dropped
/// modes.
fn forward<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    built: &QdBuilt<'_>,
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<(Vec<f64>, Vec<usize>)>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let blocks = built.blocks();
    let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
    let n = pairs.len().isqrt();
    Ok(match contraction {
        Contraction::Sc => {
            let got = qd::sc_effective_hamiltonian(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                &[],
                BATCH,
                host,
                scratch,
            )?;
            let totals = (got.iter()).map(|e| e.as_ref().map_or(0.0, |e| e.total));
            (totals.collect(), Vec::new())
        }
        Contraction::Pc => {
            let got = qd::pc_effective_hamiltonian(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                &[],
                BATCH,
                PC_FLOOR,
                host,
                host_info,
                scratch,
                info,
            )?;
            let dropped = (0..n)
                .flat_map(|r| {
                    (got[r * n + r].as_ref())
                        .map(|e| e.classes.iter().map(|c| c.dropped).collect::<Vec<_>>())
                        .unwrap_or_default()
                })
                .collect();
            let totals = (got.iter()).map(|e| e.as_ref().map_or(0.0, |e| e.total));
            (totals.collect(), dropped)
        }
    })
}

/// The head `len` of `device` down through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// What the probe reads off the point, on the host.
struct Got {
    c: Vec<f64>,
    weights: Vec<f64>,
    roots: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    energies: Vec<f64>,
    gradient_norm: f64,
    responses: Responses,
    tangents: Tangent,
    f_sa: Vec<f64>,
    qd: [Qd; 2],
    mu: [Vec<f64>; 2],
    products: Vec<Vec<f64>>,
}

/// The probe's own buffers on gpu0: the Lagrangian's sums, PC's statuses,
/// the pass's Z, z, D and W, and a host end.
struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    on_gpu: [DeviceBuf<f64>; 4],
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

/// At dynamic weights: the roots' Z-vector solves' tenants, and on gpu0
/// their orbital gradients G and Z-vectors' z_o and z_c.
struct Roots {
    spans: Option<dynamic_response::Spans>,
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
}

struct ProbeOutput {
    pass: Option<gradient::Spans>,
    sa: Sa,
    physical: Physical,
    spans: Option<Spans>,
    moved: QdMoved,
    bufs: Bufs,
    roots: Option<Roots>,
    /// The products' x_o, x_c, y_o and y_c on gpu0.
    columns: [DeviceBuf<f64>; 4],
    got: std::sync::Mutex<Option<Got>>,
}

/// The probe's extra: the weights (at dynamic weights the solve's
/// start's, counting the roots), the dynamic weights' function and the
/// columns [`Point::on_with`] takes.
struct Weighting {
    weights: Vec<f64>,
    dynamic: Option<DynamicWeights>,
    columns: Vec<Vec<f64>>,
}

/// The point's probe, at the weights its extra holds.
#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Weighting>> for Probe {
    const NAME: &'static str = "qd_point";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Weighting>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Weighting>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Weighting>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Weighting>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            reference_point::least(s),
            gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Weighting>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let f = s.functional();
        let (n, m, nc, a, q) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count, nr) = (s.dim(), s.count(), s.extra.weights.len());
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
            (nr, dim),
            1,
        );
        let (d, p) = pass.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sa = match s.extra.dynamic {
            Some(dynamic) => sa.dynamic(dynamic),
            None => sa,
        };
        let physical = Physical::sa(s, budget, (&mut device, &mut pinned), nr)?;
        let (one, walks) = (water::walks_scratch(s)?, water::qd_walks_scratch(s, nr)?);
        let spans = Spans::qd(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, nr),
            (one.0.max(walks.0), one.1.max(walks.1)),
            false,
        )?;
        let roots = (s.extra.dynamic.is_some()).then(|| Roots {
            spans: Some(dynamic_response::Spans::new(
                &mut device,
                &mut pinned,
                count,
                nr,
            )),
            gradients: budget.device(0, count * nr),
            z_o: budget.device(0, count * nr),
            z_c: budget.device(0, nr * nr * dim),
        });
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let host = [q * m * m, nr * nr * dim, n * n, count * nr]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(ProbeOutput {
            pass: Some(pass),
            sa,
            physical,
            spans: Some(spans),
            moved: QdMoved::new(s, budget, nr, PC_FLOOR)?,
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                info: budget.device::<i32>(0, 1),
                on_gpu: [count, nr * dim, n * n, n * n].map(|len| budget.device(0, len)),
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            roots,
            columns: [count, nr * dim, count, nr * dim].map(|len| budget.device(0, len)),
            got: std::sync::Mutex::new(None),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the point, then each contraction's state, step by step"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Weighting>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let w = &s.water;
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (mm, dim, count) = (w.n_mo * w.n_mo, s.dim(), s.count());
        let n3 = 3 * w.molecule.natoms() as usize;
        let nr = s.extra.weights.len();
        let pairs = Pairs::new(m, nc, a)?;
        let ProbeOutput {
            pass,
            sa,
            physical,
            spans,
            moved,
            bufs,
            roots: dynamic_roots,
            columns,
            got,
        } = out;
        let mut passing = pass.take().expect("laid out once").carve(lease)?;
        let mut tenants = spans.take().expect("laid out once").carve(lease);
        let mut solves =
            (dynamic_roots.as_mut()).map(|r| r.spans.take().expect("laid out once").carve(lease));
        let mut scratch = lease.device(0, physical.scratch());
        let point = sa.run(s, manager, held, lease, |held, mut p| {
            let roots = download(held, &p.roots, nr * dim, &mut bufs.host)?;
            let c0 = p.host_c.to_vec();
            let (b_rows, _) = manager.b_whole()?;
            let energies = p.energies.clone();

            // At dynamic weights: G, each root's orbital gradient at its
            // one-hot weights, and the roots' Z-vectors.
            let mut root_theta = vec![0.0; nr * nr * (nr - 1) / 2];
            if let (Some(r), Some(solves)) = (dynamic_roots.as_mut(), solves.as_mut()) {
                let mut gradients = Vec::with_capacity(count * nr);
                for k in 0..nr {
                    let mut e_k = vec![0.0; nr];
                    e_k[k] = 1.0;
                    gradients.extend(moved.cas_gradient(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        (&c0, &roots),
                        (&e_k, &[]),
                    )?);
                }
                let mut end = bufs.host.take().expect("the staging is home");
                end[..count * nr].copy_from_slice(&gradients);
                end = (held.gpu(0).stream())
                    .upload(&mut part_mut(&mut r.gradients, 0, count * nr), end)?
                    .sync()?;
                bufs.host = Some(end);
                solves.solve(
                    held,
                    &mut *p.relaxed,
                    (&part(&r.gradients, 0, count * nr), &p.diagonal),
                    TOLERANCE,
                    (
                        &mut part_mut(&mut r.z_o, 0, count * nr),
                        &mut part_mut(&mut r.z_c, 0, nr * nr * dim),
                    ),
                    &mut root_theta,
                )?;
            }
            let roots_dynamic = (s.extra.dynamic)
                .zip(dynamic_roots.as_ref())
                .map(|(dw, r)| Dynamic {
                    weights: (dw, &energies),
                    gradients: part(&r.gradients, 0, count * nr),
                    z: (
                        part(&r.z_o, 0, count * nr),
                        part(&r.z_c, 0, nr * nr * dim),
                        &root_theta,
                    ),
                });

            let responses =
                physical.run_dynamic(s, manager, held, lease, &mut p, roots_dynamic.as_ref())?;
            let identity: Vec<Vec<f64>> = (0..n3)
                .map(|x| (0..n3).map(|y| f64::from(u8::from(x == y))).collect())
                .collect();
            let tangents = physical.along(s, held, &p, &responses, &identity, &mut scratch)?;
            let weights = p.weights.to_vec();
            let rotating: Vec<bool> = rotating_pairs(&weights).collect();
            let (mut qds, mut mus) = (Vec::new(), Vec::new());
            for contraction in CONTRACTIONS {
                // H_eff, R, state P and W^P.
                let (totals, _) = {
                    let (host_info, info) = (&mut bufs.host_info, &mut bufs.info);
                    tenants.qd_forward(
                        held.gpu(0),
                        (p.h_mo, p.b_mo),
                        (p.sets, (p.roots, Parity::None)),
                        &weights,
                        |gpu, built, host, scratch| {
                            forward(
                                contraction,
                                gpu,
                                &f,
                                built,
                                (host, scratch),
                                (host_info, info),
                            )
                        },
                    )?
                };
                let (eigenvalues, eigenvectors) = heff(&p.energies, &totals);
                let h_eff: Vec<f64> = (0..nr * nr)
                    .map(|at| {
                        let (i, j) = (at % nr, at / nr);
                        let diagonal = if i == j { p.energies[i] } else { 0.0 };
                        diagonal + 0.5 * (totals[i * nr + j] + totals[j * nr + i])
                    })
                    .collect();
                let k = state_p(&eigenvalues);
                let (w_p, gap) = state(&eigenvalues, &eigenvectors, k)?;

                // L[W^P]: its multipliers and the extra MO adjoint.
                let rotated = rotating.iter().filter(|&&r| r).count();
                let (mut zc, mut z_o, mut z_c, mut theta, mut zeta) = (
                    vec![0.0; mm],
                    vec![0.0; count],
                    vec![0.0; nr * dim],
                    vec![0.0; rotated],
                    vec![0.0; nr * (nr - 1) / 2],
                );
                let lagrangian = {
                    let b = &mut *bufs;
                    let (host_info, info) = (&mut b.host_info, &mut b.info);
                    // The walk, spelled at each call so that its closure
                    // takes each call's signature.
                    macro_rules! walk {
                        () => {
                            |gpu, built, bars, lambda, handoff, host, scratch| {
                                water::qd_walk_at(
                                    PC_FLOOR,
                                    contraction,
                                    gpu,
                                    &f,
                                    &w_p,
                                    built,
                                    bars,
                                    lambda,
                                    handoff,
                                    host,
                                    scratch,
                                    (host_info, info),
                                )
                            }
                        };
                    }
                    let point = (p.c, p.h_ao, p.h_mo, p.b_mo);
                    let sums = (
                        &mut part_mut(&mut b.h_bar, 0, mm),
                        &mut part_mut(&mut b.lambda, 0, q * mm),
                        &mut part_mut(&mut b.x, 0, mm),
                    );
                    let outputs = (
                        &mut zc[..],
                        &mut z_o[..],
                        &mut z_c[..],
                        &mut theta[..],
                        &mut zeta[..],
                    );
                    match &roots_dynamic {
                        Some(dynamic) => tenants.qd_lagrangian_dynamic(
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            point,
                            (p.sets, (p.roots, Parity::None)),
                            (&weights, &p.energies, &w_p),
                            walk!(),
                            (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                            sums,
                            outputs,
                            dynamic,
                            None,
                            None,
                        )?,
                        None => tenants.qd_lagrangian(
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            point,
                            (p.sets, (p.roots, Parity::None)),
                            (&weights, &p.energies, &w_p),
                            walk!(),
                            (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                            sums,
                            outputs,
                            None,
                            None,
                        )?,
                    }
                };
                let h_bar = download(held, &bufs.h_bar, mm, &mut bufs.host)?;
                let lambda = download(held, &bufs.lambda, q * mm, &mut bufs.host)?;
                let x = download(held, &bufs.x, mm, &mut bufs.host)?;

                // ‖(b_o, b_c, b_Θ)‖ from the run's A and ȳ.
                let a_n = download(held, &tenants.a(), mm, &mut bufs.host)?;
                let y = download(held, &tenants.y(), nr * dim, &mut bufs.host)?;
                let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                let root = |r: usize| &roots[r * dim..(r + 1) * dim];
                let bar = |r: usize| &y[r * dim..(r + 1) * dim];
                let mut squares = 0.0;
                for r in 0..nr {
                    let mut b_c = bar(r).to_vec();
                    for s_ in 0..nr {
                        let along = dot(root(s_), bar(r));
                        b_c.iter_mut()
                            .zip(root(s_))
                            .for_each(|(b, c)| *b -= along * c);
                    }
                    squares += dot(&b_c, &b_c);
                }
                let mut rotates = rotating.iter();
                for r in 0..nr {
                    for s_ in r + 1..nr {
                        if rotates.next() == Some(&true) {
                            let tau = dot(root(s_), bar(r)) - dot(root(r), bar(s_));
                            squares += tau * tau;
                        }
                    }
                }
                let mut b_o = moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&c0, &roots),
                    (&lagrangian.mix, &zeta),
                )?;
                for qq in 0..m {
                    for pp in qq + 1..m {
                        if let Some(at) = pairs.position(pp, qq) {
                            b_o[at] += a_n[pp + m * qq];
                        }
                    }
                }
                let norm = (squares + dot(&b_o, &b_o)).sqrt();

                // L's terms at the point and PC's dropped counts there.
                let mult = QdMultipliers {
                    z_o: &z_o,
                    z_c: &z_c,
                    zc: &zc,
                    theta: &theta,
                    zeta: &zeta,
                };
                let (terms, dropped) = match s.extra.dynamic {
                    Some(dynamic) => moved.lagrangian_dynamic(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        contraction,
                        (&c0, &roots),
                        &w_p,
                        &mult,
                        dynamic,
                    )?,
                    None => moved.lagrangian(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        contraction,
                        (&c0, &roots),
                        &w_p,
                        &mult,
                    )?,
                };

                // State P's gradient: ζ's pair matrix and Θ every pair.
                let (mut pair_matrix, mut every) = (vec![0.0; nr * nr], vec![0.0; zeta.len()]);
                let (mut at, mut taken) = (0, 0);
                for r in 0..nr {
                    for t in r + 1..nr {
                        pair_matrix[r + nr * t] = zeta[at];
                        if rotating[at] {
                            every[at] = theta[taken];
                            taken += 1;
                        }
                        at += 1;
                    }
                }
                let passed = {
                    let [z_on, z_cn, d, w_ao] = &mut bufs.on_gpu;
                    point_lagrangian::pass(
                        (manager, held),
                        &mut passing,
                        (&s.dims, &s.basis, &s.aux),
                        ((p.c, m), (nc, a)),
                        (p.sets, part(&p.roots, 0, nr * dim), p.weights),
                        (part(&p.fock.inactive, 0, mm), p.ppaa_papa.0, p.ppaa_papa.1),
                        (
                            (&lagrangian.mix, Some(&pair_matrix)),
                            (&z_o, &z_c, &every),
                            &MoAdjoint {
                                h_bar: &h_bar,
                                lambda: ([None, None], &lambda),
                                x: &x,
                            },
                        ),
                        [z_on, z_cn, d, w_ao],
                        &mut bufs.host,
                    )?
                };
                mus.push(if lagrangian.a.is_empty() {
                    Vec::new()
                } else {
                    (lagrangian.p.iter().zip(&lagrangian.a))
                        .map(|(p, a)| -(p + a))
                        .collect()
                });
                qds.push(Qd {
                    contraction,
                    h_eff,
                    eigenvalues,
                    eigenvectors,
                    state: k,
                    gap,
                    w: w_p,
                    zc,
                    z_o,
                    z_c,
                    theta,
                    zeta,
                    h_bar,
                    lambda,
                    x,
                    mix: lagrangian.mix.clone(),
                    residual: lagrangian.residual,
                    products: lagrangian.products,
                    asymmetry: lagrangian.asymmetry,
                    tau: lagrangian.tau,
                    terms: terms.all(),
                    dropped,
                    norm,
                    gradient: point_lagrangian::sum((&s.basis, &s.aux, &w.molecule), &passed),
                });
            }
            // The coupled operator's products on the columns.
            let mut products = Vec::with_capacity(s.extra.columns.len());
            let [x_o, x_c, y_o, y_c] = columns;
            let len = nr * dim;
            for v in &s.extra.columns {
                let mut end = bufs.host.take().expect("the staging is home");
                for (from, to) in [
                    (&v[..count], &mut *x_o),
                    (&v[count..count + len], &mut *x_c),
                ] {
                    end = upload_at(held.gpu(0).stream(), from, to, 0, end)?;
                }
                p.relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, len), &[]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, len),
                        &mut [],
                    ),
                )?;
                let mut product = Vec::with_capacity(count + len);
                for (from, len) in [(&*y_o, count), (&*y_c, len)] {
                    end = (held.gpu(0).stream())
                        .download(end, &part(from, 0, len))?
                        .sync()?;
                    product.extend_from_slice(&end[..len]);
                }
                bufs.host = Some(end);
                products.push(product);
            }
            Ok(Got {
                c: c0,
                weights,
                roots,
                h_mo: p.host_h.to_vec(),
                b_mo: p.host_b.to_vec(),
                energies,
                gradient_norm: p.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
                responses,
                tangents,
                f_sa: p.f_sa.clone(),
                qd: qds
                    .try_into()
                    .unwrap_or_else(|_| unreachable!("a state a contraction")),
                mu: mus
                    .try_into()
                    .unwrap_or_else(|_| unreachable!("a μ a contraction")),
                products,
            })
        })?;
        *got.get_mut().expect("unpoisoned") = Some(point);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Weighting>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Weighting>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// [`Point::lagrangian`]'s plan's extra: the weights, the dynamic
/// weights' function, the contraction, W^P, the multipliers (Z, z, z^c,
/// Θ, ζ) and the moves.
struct Job {
    weights: Vec<f64>,
    dynamic: Option<DynamicWeights>,
    contraction: Contraction,
    w: Vec<f64>,
    multipliers: [Vec<f64>; 5],
    at: Vec<(Vec<f64>, Vec<f64>)>,
}

struct MovedOutput {
    sa: Sa,
    moved: QdMoved,
    got: std::sync::Mutex<Vec<([f64; 7], Vec<usize>)>>,
}

/// [`Point::lagrangian`]'s probe.
#[derive(Clone, Copy)]
struct MovedProbe;

impl Step<Run<MovedOutput, Job>> for MovedProbe {
    const NAME: &'static str = "qd_moved";
    type Output = MovedOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<MovedOutput, Job>) -> &Slot<MovedOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<MovedOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<MovedOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(MovedOutput {
            sa,
            moved: QdMoved::new(s, budget, s.extra.weights.len(), PC_FLOOR)?,
            got: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn compute(
        out: &mut MovedOutput,
        view: &View<'_, Run<MovedOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let job = &s.extra;
        let [z_o, z_c, zc, theta, zeta] = &job.multipliers;
        let mult = QdMultipliers {
            z_o,
            z_c,
            zc,
            theta,
            zeta,
        };
        let MovedOutput { sa, moved, got } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            for (c, roots) in &job.at {
                let (terms, dropped) = match job.dynamic {
                    Some(dynamic) => moved.lagrangian_dynamic(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        job.contraction,
                        (c, roots),
                        &job.w,
                        &mult,
                        dynamic,
                    )?,
                    None => moved.lagrangian(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        job.contraction,
                        (c, roots),
                        &job.w,
                        &mult,
                    )?,
                };
                got.push((terms.all(), dropped));
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<MovedOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<MovedOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
