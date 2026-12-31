//! The NEVPT2 side of the water point (`fb_mcscf::testing::water`, whose
//! items this module carries under their names): the functional's shape
//! over it ([`Shape`]), L's evaluation at a moved point ([`Moved`]) with
//! the class walk backwards ([`walk`]), and the QD Lagrangian's
//! ([`QdMoved`], [`qd_walk`]).

use fb_ci::rdm;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::testing::upload_at;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
pub(crate) use fb_mcscf::testing::water::*;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};

/// The functional's shape over a [`Shared`].
pub(crate) trait Shape {
    /// The functional's shape, all-electron.
    fn functional(&self) -> Functional;
}

impl<E> Shape for Shared<E> {
    fn functional(&self) -> Functional {
        let w = &self.water;
        Functional {
            counts: Counts {
                aux: self.dims.n_aux,
                core: w.n_core,
                act: w.n_act,
                virt: w.n_mo - w.n_core - w.n_act,
            },
            frozen: 0,
            electrons: w.electrons.0 + w.electrons.1,
            tile_bytes: TILE_BYTES,
        }
    }
}

/// The correlation energy's contraction, the class walk [`Moved`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Contraction {
    /// Strongly contracted.
    Sc,
    /// Partially contracted.
    Pc,
}

/// Every walk at its whole extent.
pub(crate) const BATCH: fb_mrpt::class::Batch = fb_mrpt::class::Batch::Width(0);
/// PC's floor at this point, of S's largest eigenvalue: 1e-5, not the
/// energy's round-off cut. Three classes' metrics carry near-null modes,
/// 1e-7 to 2e-6 of their largest, which a move of the root lifts linearly:
/// at the round-off cut they are kept and E_corr is near a pole along the
/// CI (a stencil's derivative 0.23 against the adjoint's 7e-3); at 1e-5
/// they are dropped at every point a stencil reaches, the dropped counts
/// constant ([44, 44, 0, 0, 0, 2, 2, 3]), and the next kept mode, 1.3e-4,
/// is an order clear of the floor.
pub(crate) const PC_FLOOR: f64 = 1e-5;

/// The single-state Lagrangian's multipliers, held over a moved point:
/// Z over the packed pairs, z in the root's full layout and z^c (`n_mo²`
/// column-major), as `lagrangian::Tenants::lagrangian` leaves them.
pub(crate) struct Multipliers<'m> {
    /// Z over the packed pairs.
    pub z_o: &'m [f64],
    /// z in the root's full layout.
    pub z_c: &'m [f64],
    /// z^c, `n_mo²` column-major.
    pub zc: &'m [f64],
}

/// L's terms at a point (`docs/nevpt2_gradient.md`, "The single-state
/// Lagrangian"): `L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Terms {
    /// E_cas.
    pub e_cas: f64,
    /// E_corr.
    pub e_corr: f64,
    /// Z · g_orb.
    pub orbital: f64,
    /// z · g_ci.
    pub ci: f64,
    /// ⟨z^c, f⟩.
    pub phi: f64,
}

impl Terms {
    /// L, then each term in the doc's order.
    pub(crate) fn all(&self) -> [f64; 6] {
        let l = self.e_cas + self.e_corr + self.orbital + self.ci + self.phi;
        [l, self.e_cas, self.e_corr, self.orbital, self.ci, self.phi]
    }
}

/// L's evaluation at a moved point, the multipliers held (the QD
/// stationarity extends it): at orbitals C′ and a unit root c′, every
/// term rebuilt there. h and B over C′ on the host and up; E_corr by the
/// builders and the class walk, ε rebuilt; the active space at C′, the
/// Fock by `fock::build` at c′'s RDMs, so E_cas, g_orb and f = F^I + F^A;
/// and H₀ c′ by the spare sigma over C′'s active space, so
/// `g_ci = 2 (H₀ − E) c′`.
pub(crate) struct Moved {
    c: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl Moved {
    /// The evaluation's buffers from `budget` at the water's shape.
    pub(crate) fn new<E>(s: &Shared<E>, budget: &Budget<'_>) -> Result<Self> {
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (sd, sp) = f.sc_energy_scratch(dim, BATCH)?;
        let (pd, pp) = fb_mrpt::nevpt2::pc::class_energies_scratch(&f.counts, BATCH, s.lwork)?;
        let (bd, bp) = f.builders_scratch(dim)?;
        let scratch = [
            sd,
            pd,
            bd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            sp,
            pp,
            bp,
            n * m,
            q * m * m,
            m * m,
            dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(Self {
            c: dev(n * m),
            vector: dev(dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(f.arrays_len()),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            sigma: dev(dim),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
        })
    }

    /// L's terms at the orbitals `c` (`n_ao × n_mo` column-major) and the
    /// unit root `vector`, both on the host, `held` the multipliers held,
    /// over `p`'s strings, AO core Hamiltonian, spare sigma and active-space
    /// scratch, `b_rows` the manager's B read back whole.
    ///
    /// # Panics
    /// If the host end is out, left so by a read that failed.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, its walk and the multipliers"
    )]
    #[expect(clippy::too_many_lines, reason = "L, term by term")]
    pub(crate) fn lagrangian<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut Point<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, vector): (&[f64], &[f64]),
        mult: &Multipliers<'_>,
    ) -> Result<Terms> {
        let f = s.functional();
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, w.n_core, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let host_h = host_h_mo(n, &w.h, c, m);
        let host_b = host_b_mo(&s.dims, &s.basis, b_rows, c, m);
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (c, &mut self.c),
            (vector, &mut self.vector),
            (&host_h[..], &mut self.h_mo),
            (&host_b[..], &mut self.b_mo),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);

        // E_corr over E(h, B, c), ε rebuilt.
        let e_corr = {
            let gpu = held.gpu(0);
            let integrals = (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m));
            let vector = part(&self.vector, 0, dim);
            match contraction {
                Contraction::Sc => {
                    fb_mrpt::nevpt2::adjoint::sc_energy(
                        gpu,
                        &f,
                        integrals,
                        p.sets,
                        (&vector, Parity::None),
                        BATCH,
                        &mut self.arrays,
                        &mut self.host,
                        &mut self.scratch,
                    )?
                    .total
                }
                Contraction::Pc => {
                    let built = fb_mrpt::nevpt2::adjoint::builders(
                        gpu,
                        &f,
                        integrals,
                        p.sets,
                        (&vector, Parity::None),
                        &mut self.arrays,
                        &mut self.host,
                        &mut self.scratch,
                    )?;
                    fb_mrpt::nevpt2::pc::class_energies(
                        gpu,
                        &f.counts,
                        &built.blocks(),
                        &built.inputs(),
                        BATCH,
                        PC_FLOOR,
                        &mut self.host,
                        &mut self.host_info,
                        &mut self.scratch,
                        &mut self.info,
                    )?
                    .total
                }
            }
        };

        // The active space and the Fock at C′ and c′'s RDMs.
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
        let (g, end) = read(held, &matrices.gradient, count, end)?;
        let (f_i, end) = read(held, &matrices.inactive, m * m, end)?;
        let (f_a, end) = read(held, &matrices.active, m * m, end)?;
        let orbital: f64 = g.iter().zip(mult.z_o).map(|(g, z)| g * z).sum();
        let phi: f64 = f_i
            .iter()
            .zip(&f_a)
            .zip(mult.zc)
            .map(|((i, a), z)| (i + a) * z)
            .sum();

        // g_ci = 2 (H₀ − E) c′, H₀ over C′'s active space.
        let (h_eff, end) = read(held, &into.h_eff, a * a, end)?;
        let (eri, end) = read(held, &into.eri, a.pow(4), end)?;
        let end = p
            .spare
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
            .sync()?;
        p.spare.apply(
            held.gpu(0),
            p.sets.0,
            p.sets.1,
            CiLayout::Full,
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.sigma, 0, dim),
            &mut self.scratch,
        )?;
        let (h_c, end) = read(held, &self.sigma, dim, end)?;
        self.host = Some(end);
        let energy: f64 = h_c.iter().zip(vector).map(|(h, c)| h * c).sum();
        let ci: f64 = h_c
            .iter()
            .zip(vector)
            .zip(mult.z_c)
            .map(|((h, c), z)| 2.0 * (h - energy * c) * z)
            .sum();
        Ok(Terms {
            e_cas,
            e_corr,
            orbital,
            ci,
            phi,
        })
    }
}

/// `contraction`'s class walk backwards over the builders' `built`, as
/// `lagrangian::Tenants::lagrangian` takes it, PC's at [`PC_FLOOR`]:
/// [`walk_at`]'s.
#[expect(clippy::too_many_arguments, reason = "sc_adjoint's walk and PC's ends")]
pub(crate) fn walk<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    built: &fb_mrpt::nevpt2::adjoint::Built<'_>,
    bars: &mut fb_mrpt::nevpt2::sc_adjoint::EnergyBars<'_>,
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    info: (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<fb_mrpt::nevpt2::sc::ClassEnergies>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let walked = (built, bars, lambda, host, scratch);
    walk_at((contraction, PC_FLOOR), gpu, f, walked, info)
}

/// `contraction`'s class walk backwards over the builders' `built`, as
/// `lagrangian::Tenants::lagrangian` takes it, PC's at `floor` (0 is the
/// energy's, the `[nevpt2]` step's); PC's class energies as SC's, the
/// norms and amplitudes empty.
#[expect(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(crate) fn walk_at<H>(
    (contraction, floor): (Contraction, f64),
    gpu: &GpuResources,
    f: &Functional,
    (built, bars, lambda, host, scratch): (
        &fb_mrpt::nevpt2::adjoint::Built<'_>,
        &mut fb_mrpt::nevpt2::sc_adjoint::EnergyBars<'_>,
        (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut fb_core_gpu::device::PartMut<'_, f64>,
    ),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<fb_mrpt::nevpt2::sc::ClassEnergies>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    use fb_mrpt::nevpt2::sc::{ClassEnergies, ClassEnergy};
    let counts = f.counts;
    match contraction {
        Contraction::Sc => fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            bars,
            lambda,
            host,
            scratch,
        ),
        Contraction::Pc => fb_mrpt::nevpt2::pc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            floor,
            bars,
            lambda,
            host,
            host_info,
            scratch,
            info,
        )
        .map(|e| ClassEnergies {
            classes: e.classes.map(|c| ClassEnergy {
                norm: 0.0,
                energy: c.energy,
                amplitudes: Vec::new(),
            }),
            total: e.total,
        }),
    }
}

/// The scratch either walk backwards takes, `(device, pinned)`.
pub(crate) fn walks_scratch<E>(s: &Shared<E>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let sc = fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint_scratch(&c, BATCH)?;
    let pc = fb_mrpt::nevpt2::pc_adjoint::class_energies_adjoint_scratch(&c, BATCH, s.lwork)?;
    Ok((sc.0.max(pc.0), sc.1.max(pc.1)))
}

/// `contraction`'s QD walk backwards at W over `qd`'s pair inputs, as
/// `lagrangian::Tenants::qd_lagrangian` takes it (`qd_adjoint`'s walk):
/// SC-QD's couplings at H̄ = W, or PC-QD's at [`PC_FLOOR`].
#[expect(clippy::too_many_arguments, reason = "qd_adjoint's walk and PC's ends")]
pub(crate) fn qd_walk<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &fb_mrpt::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [fb_mrpt::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut fb_mrpt::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<()>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let blocks = qd.blocks();
    let pairs = qd.pairs();
    match contraction {
        Contraction::Sc => {
            fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                bars,
                lambda,
                &mut *handoff,
                host,
                scratch,
            )?;
        }
        Contraction::Pc => {
            fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                PC_FLOOR,
                bars,
                lambda,
                &mut *handoff,
                (host, host_info),
                scratch,
                info,
            )?;
        }
    }
    Ok(())
}

/// The scratch either QD walk backwards takes over `roots`, `(device,
/// pinned)`.
pub(crate) fn qd_walks_scratch<E>(s: &Shared<E>, roots: usize) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let sc = fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&c, BATCH)?;
    let pc = fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(
        &c, roots, BATCH, s.lwork,
    )?;
    Ok((sc.0.max(pc.0), sc.1.max(pc.1)))
}

/// [`qd_walk`] returning the couplings' totals C_MN, `n²` row-major as the
/// walk's pair inputs (`C_MN` at `M n + N`): H_eff = E δ + ½ (C + Cᵀ).
#[expect(clippy::too_many_arguments, reason = "qd_adjoint's walk and PC's ends")]
pub(crate) fn qd_walk_totals<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &fb_mrpt::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [fb_mrpt::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut fb_mrpt::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<Vec<f64>>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let blocks = qd.blocks();
    let pairs = qd.pairs();
    Ok(match contraction {
        Contraction::Sc => fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
            gpu,
            &f.counts,
            &blocks,
            &pairs,
            w,
            BATCH,
            bars,
            lambda,
            &mut *handoff,
            host,
            scratch,
        )?
        .iter()
        .map(|e| e.total)
        .collect(),
        Contraction::Pc => fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
            gpu,
            &f.counts,
            &blocks,
            &pairs,
            w,
            BATCH,
            PC_FLOOR,
            bars,
            lambda,
            &mut *handoff,
            (host, host_info),
            scratch,
            info,
        )?
        .iter()
        .map(|e| e.total)
        .collect(),
    })
}

/// The QD Lagrangian's multipliers, held over a moved point, as
/// `lagrangian::Tenants::qd_lagrangian` leaves them: Z over the packed
/// pairs, z every root's in the full layout side by side, z^c (`n_mo²`
/// column-major), Θ a rotating pair each and ζ every pair r < s.
pub(crate) struct QdMultipliers<'m> {
    /// Z over the packed pairs.
    pub z_o: &'m [f64],
    /// z, every root's in the full layout, side by side.
    pub z_c: &'m [f64],
    /// z^c, `n_mo²` column-major.
    pub zc: &'m [f64],
    /// Θ, a rotating pair each.
    pub theta: &'m [f64],
    /// ζ, every pair r < s.
    pub zeta: &'m [f64],
}

/// L_QD's terms at a point (`docs/nevpt2_gradient.md`, "The QD functional
/// and its Lagrangian"): `L = Σ_M ρ_M E_M + Σ_MN W_MN C_MN + Z · g_SA +
/// Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr)
/// ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩`, `E[W]` its first two.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QdTerms {
    /// Σ_M ρ_M E_M.
    pub e_cas: f64,
    /// Σ_MN W_MN C_MN.
    pub e_corr: f64,
    /// Z · g_SA.
    pub orbital: f64,
    /// Σ_r 2 w_r z_r · (H − E_r) c_r.
    pub ci: f64,
    /// Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩.
    pub pairs: f64,
    /// ⟨z^c, f^SA⟩.
    pub phi: f64,
}

impl QdTerms {
    /// L, then each term in the doc's order.
    pub(crate) fn all(&self) -> [f64; 7] {
        let l = self.e_cas + self.e_corr + self.orbital + self.ci + self.pairs + self.phi;
        [
            l,
            self.e_cas,
            self.e_corr,
            self.orbital,
            self.ci,
            self.pairs,
            self.phi,
        ]
    }

    /// `E[W] = Σ_M ρ_M E_M + Σ_MN W_MN C_MN`.
    pub(crate) fn energy(&self) -> f64 {
        self.e_cas + self.e_corr
    }
}

/// The CASSCF's terms at a point ([`QdMoved::cas_terms`]).
pub(crate) struct CasTerms {
    /// The roots' energies, V_nn included, and their weights.
    pub energies: Vec<f64>,
    pub weights: Vec<f64>,
    /// g_SA over the packed pairs.
    pub gradient: Vec<f64>,
    /// f^SA, `n_mo²` column-major.
    pub fock: Vec<f64>,
    /// H c_r, side by side.
    pub sigma: Vec<f64>,
}

/// What [`QdMoved`] evaluates over the roots at a moved point: the weights,
/// every root's energy, the orbital, CI and pair terms, and f^SA at the
/// weights, `n_mo²`.
struct CasSide {
    weights: Vec<f64>,
    energies: Vec<f64>,
    orbital: f64,
    ci: f64,
    pairs: f64,
    fock: Vec<f64>,
}

/// The Fock at one density over a moved point's orbitals: E_core, the
/// orbital gradient and f = F^I + F^A, `n_mo²`.
struct FockAt {
    e_core: f64,
    gradient: Vec<f64>,
    fock: Vec<f64>,
}

/// The bus's shared inputs and its manager.
pub(crate) struct Bus<'v, E> {
    pub shared: &'v Shared<E>,
    pub manager: &'v EriManager,
}

/// A moved point on the host: the orbitals C′ (`n_ao × n_mo`), the unit
/// roots side by side, and the manager's B read back whole.
pub(crate) struct MovedTo<'c> {
    pub c: &'c [f64],
    pub roots: &'c [f64],
    pub b_rows: &'c [f64],
}

/// The root [`QdMoved::root_lagrangian`] is of: r, its frame R (`n_mo²`
/// column-major) and its multipliers, held, and the weights' function at
/// dynamic weights.
pub(crate) struct OwnRoot<'r> {
    pub root: usize,
    pub frame: &'r [f64],
    pub multipliers: QdMultipliers<'r>,
    pub dynamic: Option<DynamicWeights>,
}

/// L_QD's evaluation at a moved point, the multipliers held (the
/// QD sibling of [`Moved`]): at orbitals C′ and unit roots c′_r, every term
/// rebuilt there. h and B over C′ on the host and up; the couplings C_MN by
/// `qd_adjoint::builders` (each root's own dm3 and f3s, each ordered
/// pair's transition dm3, ε at γ_SA rebuilt from the roots) and the QD walk
/// forward, `qd::sc_effective_hamiltonian` or `qd::pc_effective_hamiltonian`
/// at its floor; the active space at C′ and the Fock by `fock::build` at
/// γ_SA's RDMs, so g_SA and f^SA = F^I + F^A; and H₀ c′_r by the spare sigma
/// over C′'s active space, so E_r, each root's CI term and each pair's
/// ⟨c_s|H|c_r⟩.
pub(crate) struct QdMoved {
    roots: usize,
    floor: f64,
    c: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl QdMoved {
    /// The evaluation's buffers from `budget` at the water's shape over
    /// `roots` roots, PC's walk at `floor` ([`SA_PC_FLOOR`] at [`Sa`]'s
    /// points).
    pub(crate) fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        roots: usize,
        floor: f64,
    ) -> Result<Self> {
        use fb_mrpt::nevpt2::{pc, qd_adjoint, sc};
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (bd, bp) = f.builders_scratch(dim)?;
        let (sd, sp) = sc::class_energies_scratch(&f.counts, BATCH)?;
        let (pd, pp) = pc::class_energies_scratch(&f.counts, BATCH, s.lwork)?;
        let scratch = [
            bd,
            sd,
            pd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            bp,
            sp,
            pp,
            n * m,
            q * m * m,
            m * m,
            roots * dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(Self {
            roots,
            floor,
            c: dev(n * m),
            vectors: dev(roots * dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(qd_adjoint::arrays_len(&f, roots).0),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            sigma: dev(dim),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
        })
    }

    /// C′ and the roots up, and h and B over C′ on the host and up.
    fn upload<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        b_rows: &[f64],
        c: &[f64],
        roots: &[f64],
    ) -> Status {
        let (n, m) = (s.dims.n_ao, s.water.n_mo);
        let host_h = host_h_mo(n, &s.water.h, c, m);
        let host_b = host_b_mo(&s.dims, &s.basis, b_rows, c, m);
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (c, &mut self.c),
            (roots, &mut self.vectors),
            (&host_h[..], &mut self.h_mo),
            (&host_b[..], &mut self.b_mo),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);
        Ok(())
    }

    /// The active space at the uploaded C′ into `self.integrals`, and the
    /// Fock there at `self.gamma` and `self.gamma2`: E_core, the energy and
    /// the orbital gradient, F^I and F^A on the host.
    #[expect(clippy::type_complexity, reason = "the Fock's three host reads")]
    fn fock<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let count = s.count();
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
        let (_, end) = fock::build(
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
        let (g, end) = read(held, &matrices.gradient, count, end)?;
        let (f_i, end) = read(held, &matrices.inactive, m * m, end)?;
        let (f_a, end) = read(held, &matrices.active, m * m, end)?;
        self.host = Some(end);
        Ok((e_core, g, f_i, f_a))
    }

    /// γ_SA at `weights` over the uploaded roots into `self.gamma` and
    /// `self.gamma2`, what [`QdMoved::fock`] reads.
    fn average(&mut self, held: &mut Held<'_>, p: &SaPoint<'_, '_, '_>, weights: &[f64]) -> Status {
        let (dim, a) = (self.sigma.len(), self.gamma.len().isqrt());
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            weights,
            &part(&self.vectors, 0, self.roots * dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.scratch,
        )
    }

    /// H c′_r of the uploaded roots, side by side, over the active space
    /// [`QdMoved::fock`] left and its `e_core`.
    fn sigmas(
        &mut self,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        e_core: f64,
    ) -> Result<Vec<f64>> {
        let (nr, dim) = (self.roots, self.sigma.len());
        let a = self.gamma.len().isqrt();
        let end = self.host.take().expect("the host end is home");
        let (h_eff, end) = read(held, &self.integrals[0], a * a, end)?;
        let (eri, end) = read(held, &self.integrals[1], a.pow(4), end)?;
        let mut end = p
            .spare
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
            .sync()?;
        let mut h_c = Vec::with_capacity(nr * dim);
        for r in 0..nr {
            p.spare.apply(
                held.gpu(0),
                p.sets.0,
                p.sets.1,
                CiLayout::Full,
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.sigma, 0, dim),
                &mut self.scratch,
            )?;
            let (hc, back) = read(held, &self.sigma, dim, end)?;
            end = back;
            h_c.extend(hc);
        }
        self.host = Some(end);
        Ok(h_c)
    }

    /// The CASSCF's own terms at the orbitals and the unit roots `at`, both
    /// on the host, at `p`'s weights, or at w(E) of the roots' energies there
    /// under `dynamic`: what an L of any method is made of beside its
    /// correlation energy. h, B and the roots there are left up
    /// ([`QdMoved::uploaded`]).
    pub(crate) fn cas_terms<E>(
        &mut self,
        bus: &Bus<'_, E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        at: &MovedTo<'_>,
        dynamic: Option<DynamicWeights>,
    ) -> Result<CasTerms> {
        let (s, mut weights) = (bus.shared, p.weights.to_vec());
        self.upload(s, held, at.b_rows, at.c, at.roots)?;
        let mut of = self.fock_at(bus, held, p, &weights)?;
        let sigma = self.sigmas(held, p, of.e_core)?;
        let columns = at.roots.chunks(s.dim()).zip(sigma.chunks(s.dim()));
        let energies: Vec<f64> = columns
            .map(|(c, h)| c.iter().zip(h).map(|(c, h)| c * h).sum())
            .collect();
        if let Some(dynamic) = dynamic {
            weights = dynamic.weights(&energies);
            of = self.fock_at(bus, held, p, &weights)?;
        }
        Ok(CasTerms {
            energies,
            weights,
            gradient: of.gradient,
            fock: of.fock,
            sigma,
        })
    }

    /// h, B and the roots of the last moved point, on gpu0.
    pub(crate) fn uploaded(&self) -> [&DeviceBuf<f64>; 3] {
        [&self.h_mo, &self.b_mo, &self.vectors]
    }

    /// The orbital gradient of `Σ_M mix_M E_M + Σ_{r<s} zeta_sr ⟨c_s|H|c_r⟩`
    /// at the orbitals `c` and the unit `roots` (host, side by side): g^ρ +
    /// Σ ζ_sr g^(sr), the CAS part of the Z-vector's b_o, by one
    /// `fock::build` at Σ_M mix_M γ_M plus each pair's symmetrized
    /// transition RDMs times ζ (`trans_rdm12`), the core once, as tr W = 1
    /// takes it.
    ///
    /// # Panics
    /// If the host end is out, left so by a read that failed.
    #[expect(clippy::too_many_arguments, reason = "the point, the mix and ζ")]
    pub(crate) fn cas_gradient<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        (c, roots): (&[f64], &[f64]),
        (mix, zeta): (&[f64], &[f64]),
    ) -> Result<Vec<f64>> {
        let a = s.water.n_act;
        let (dim, nr) = (s.dim(), self.roots);
        self.upload(s, held, b_rows, c, roots)?;
        let (mut gamma, mut gamma2) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
        let mut add = |held: &mut Held<'_>, this: &mut Self, scale: f64| -> Status {
            let end = this.host.take().expect("the host end is home");
            let (g1, end) = read(held, &this.gamma, a * a, end)?;
            let (g2, end) = read(held, &this.gamma2, a.pow(4), end)?;
            this.host = Some(end);
            for (x, y) in gamma.iter_mut().zip(&g1) {
                *x += scale * y;
            }
            for (x, y) in gamma2.iter_mut().zip(&g2) {
                *x += scale * y;
            }
            Ok(())
        };
        for (r, &rho) in mix.iter().enumerate() {
            rdm::rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                &[1.0],
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.gamma, 0, a * a),
                &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
                &mut self.scratch,
            )?;
            add(held, self, rho)?;
        }
        let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s_| (r, s_)));
        for ((r, s_), &z) in pairs.zip(zeta) {
            if z == 0.0 {
                continue;
            }
            rdm::trans_rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                &part(&self.vectors, s_ * dim, dim),
                &part(&self.vectors, r * dim, dim),
                &mut part_mut(&mut self.gamma, 0, a * a),
                &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
                &mut self.scratch,
            )?;
            add(held, self, z)?;
        }
        let mut end = self.host.take().expect("the host end is home");
        for (host, device) in [
            (&gamma[..], &mut self.gamma),
            (&gamma2[..], &mut self.gamma2),
        ] {
            end = upload_at(held.gpu(0).stream(), host, device, 0, end)?;
        }
        self.host = Some(end);
        let (_, g, _, _) = self.fock(s, manager, held, p)?;
        Ok(g)
    }

    /// L_QD's terms at the orbitals `c` (`n_ao × n_mo` column-major) and the
    /// unit `roots` side by side, both on the host, at the symmetric `w`
    /// (`n²`, `W_MN` at `M + n N`), `mult` the multipliers held, over `p`'s
    /// strings, weights, AO core Hamiltonian, spare sigma and active-space
    /// scratch, `b_rows` the manager's B read back whole; and, for PC, the
    /// cut's dropped modes of each root's eight classes, root after root
    /// (empty for SC).
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, its walk, W and the multipliers"
    )]
    pub(crate) fn lagrangian<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
    ) -> Result<(QdTerms, Vec<usize>)> {
        self.lagrangian_at(
            s,
            manager,
            held,
            p,
            b_rows,
            contraction,
            (c, roots),
            w,
            mult,
            None,
        )
    }

    /// Each root's own SC norms N_k at `(c, roots)` (as
    /// [`QdMoved::lagrangian`] takes them): the root's own entry of
    /// `qd_adjoint::builders` walked as a transition (`sc::transition_norms`),
    /// every class's packed norms in `Class::ALL`'s order, root after root.
    pub(crate) fn own_norms<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        (c, roots): (&[f64], &[f64]),
    ) -> Result<Vec<f64>> {
        use fb_mrpt::class::Class;
        use fb_mrpt::nevpt2::qd_adjoint;
        use fb_mrpt::nevpt2::sc::{perturbers, transition_norms};
        let f = s.functional();
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (dim, nr) = (s.dim(), self.roots);
        self.upload(s, held, b_rows, c, roots)?;
        let gpu = held.gpu(0);
        let built = qd_adjoint::builders(
            gpu,
            &f,
            p.weights,
            (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m)),
            p.sets,
            (&part(&self.vectors, 0, nr * dim), Parity::None),
            &mut self.arrays,
            &mut self.host,
            &mut self.scratch,
        )?;
        let (blocks, pairs) = (built.blocks(), built.pairs());
        let mut out = Vec::new();
        for r in 0..nr {
            for class in Class::ALL {
                let mut into = vec![0.0; perturbers(class, &f.counts)];
                transition_norms(
                    gpu,
                    class,
                    &f.counts,
                    &blocks,
                    &pairs[r * nr + r],
                    BATCH,
                    &mut into,
                    &mut self.host,
                    &mut self.scratch,
                )?;
                out.extend(into);
            }
        }
        Ok(out)
    }

    /// [`QdMoved::lagrangian`] with the weights moving with the roots
    /// (`docs/nevpt2_gradient.md`, "Dynamic weights"): the roots'
    /// energies E_r at C′ first, then w(E) by `dynamic`, then every term
    /// that reads a weight at it (ε and γ_SA in the builders, g_SA and
    /// f^SA, the CI and pair terms); which pairs rotate, Θ's order, is the
    /// point's.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, its walk, W, the multipliers and the weights' function"
    )]
    pub(crate) fn lagrangian_dynamic<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
        dynamic: DynamicWeights,
    ) -> Result<(QdTerms, Vec<usize>)> {
        self.lagrangian_at(
            s,
            manager,
            held,
            p,
            b_rows,
            contraction,
            (c, roots),
            w,
            mult,
            Some(dynamic),
        )
    }

    /// L_QD's terms at `p`'s weights, or at w(E) of the roots' energies at
    /// C′ under `dynamic`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, its walk, W, the multipliers and the weights' function"
    )]
    fn lagrangian_at<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        contraction: Contraction,
        (c, roots): (&[f64], &[f64]),
        w: &[f64],
        mult: &QdMultipliers<'_>,
        dynamic: Option<DynamicWeights>,
    ) -> Result<(QdTerms, Vec<usize>)> {
        use fb_mrpt::nevpt2::{qd, qd_adjoint};
        let f = s.functional();
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (dim, nr) = (s.dim(), self.roots);
        self.upload(s, held, b_rows, c, roots)?;
        let side = self.cas_side(&Bus { shared: s, manager }, held, p, roots, mult, dynamic)?;
        let (weights, energies) = (&side.weights, &side.energies);
        let phi: f64 = side.fock.iter().zip(mult.zc).map(|(f, z)| f * z).sum();

        // Σ_MN W_MN C_MN over E(h, B, c_1 … c_n), ε at γ_SA rebuilt.
        let (couplings, dropped) = {
            let gpu = held.gpu(0);
            let built = qd_adjoint::builders(
                gpu,
                &f,
                weights,
                (part(&self.h_mo, 0, m * m), part(&self.b_mo, 0, q * m * m)),
                p.sets,
                (&part(&self.vectors, 0, nr * dim), Parity::None),
                &mut self.arrays,
                &mut self.host,
                &mut self.scratch,
            )?;
            let blocks = built.blocks();
            let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
            match contraction {
                Contraction::Sc => (
                    qd::sc_effective_hamiltonian(
                        gpu,
                        &f.counts,
                        &blocks,
                        &pairs,
                        &[],
                        BATCH,
                        &mut self.host,
                        &mut self.scratch,
                    )?
                    .iter()
                    .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                    .collect::<Vec<f64>>(),
                    Vec::new(),
                ),
                Contraction::Pc => {
                    let got = qd::pc_effective_hamiltonian(
                        gpu,
                        &f.counts,
                        &blocks,
                        &pairs,
                        &[],
                        BATCH,
                        self.floor,
                        &mut self.host,
                        &mut self.host_info,
                        &mut self.scratch,
                        &mut self.info,
                    )?;
                    let dropped = (0..nr)
                        .flat_map(|r| {
                            got[r * nr + r]
                                .as_ref()
                                .map(|e| e.classes.iter().map(|c| c.dropped).collect::<Vec<_>>())
                                .unwrap_or_default()
                        })
                        .collect();
                    (
                        got.iter()
                            .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                            .collect(),
                        dropped,
                    )
                }
            }
        };
        let e_corr: f64 = (0..nr)
            .flat_map(|i| (0..nr).map(move |j| (i, j)))
            .map(|(i, j)| w[i + nr * j] * couplings[i * nr + j])
            .sum();

        let e_cas: f64 = (0..nr).map(|r| w[r + nr * r] * energies[r]).sum();
        Ok((
            QdTerms {
                e_cas,
                e_corr,
                orbital: side.orbital,
                ci: side.ci,
                pairs: side.pairs,
                phi,
            },
            dropped,
        ))
    }

    /// L's terms over the roots alone at the uploaded C′ and `roots`, at
    /// `p`'s weights, or at w(E) of the roots' energies there under
    /// `dynamic`.
    fn cas_side<E>(
        &mut self,
        bus: &Bus<'_, E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        roots: &[f64],
        mult: &QdMultipliers<'_>,
        dynamic: Option<DynamicWeights>,
    ) -> Result<CasSide> {
        let s = bus.shared;
        let (dim, nr) = (s.dim(), self.roots);
        let mut weights = p.weights.to_vec();
        let root = |r: usize| &roots[r * dim..(r + 1) * dim];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();

        let mut at = self.fock_at(bus, held, p, &weights)?;

        // H₀ c′_r over C′'s active space: E_r, the CI terms and the pairs'.
        let h_c = self.sigmas(held, p, at.e_core)?;
        let hc = |r: usize| &h_c[r * dim..(r + 1) * dim];
        let energies: Vec<f64> = (0..nr).map(|r| dot(root(r), hc(r))).collect();

        // The weights moving with the roots: w(E) at C′, and γ_SA, g_SA and
        // f^SA again at them.
        if let Some(dynamic) = dynamic {
            weights = dynamic.weights(&energies);
            at = self.fock_at(bus, held, p, &weights)?;
        }
        let orbital: f64 = at.gradient.iter().zip(mult.z_o).map(|(g, z)| g * z).sum();
        let ci: f64 = (0..nr)
            .map(|r| {
                let z = &mult.z_c[r * dim..(r + 1) * dim];
                2.0 * weights[r]
                    * hc(r)
                        .iter()
                        .zip(root(r))
                        .zip(z)
                        .map(|((h, c), z)| (h - energies[r] * c) * z)
                        .sum::<f64>()
            })
            .sum();
        let mut pairs = 0.0;
        let mut rotating = fb_mcscf::zvector::rotating_pairs(p.weights);
        let mut theta = mult.theta.iter();
        let mut k = 0;
        for r in 0..nr {
            for s_ in r + 1..nr {
                let mut coefficient = mult.zeta[k];
                if rotating.next() == Some(true) {
                    let t = theta.next().expect("a Θ a rotating pair");
                    coefficient += 2.0 * (weights[r] - weights[s_]) * t;
                }
                pairs += coefficient * dot(root(s_), hc(r));
                k += 1;
            }
        }
        Ok(CasSide {
            weights,
            energies,
            orbital,
            ci,
            pairs,
            fock: at.fock,
        })
    }

    /// Σ_r w_r γ_r at `weights` into `self.gamma` and `self.gamma2`, then
    /// the active space and the Fock at the uploaded C′ there.
    fn fock_at<E>(
        &mut self,
        bus: &Bus<'_, E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        weights: &[f64],
    ) -> Result<FockAt> {
        self.average(held, p, weights)?;
        let (e_core, gradient, f_i, f_a) = self.fock(bus.shared, bus.manager, held, p)?;
        let fock = f_i.iter().zip(&f_a).map(|(i, a)| i + a).collect();
        Ok(FockAt {
            e_core,
            gradient,
            fock,
        })
    }

    /// Root `of.root`'s own-Fock Lagrangian's terms
    /// (`docs/caspt2_gradient.md`, "One root of a state average") at `at`:
    /// E_r, then `correlation` over `[h, B, c_r]` in the frame C′ R for the
    /// correlation energy, and ⟨z^c, f(γ_r)⟩ there; the weights w(E) of the
    /// roots' energies under `of.dynamic`.
    pub(crate) fn root_lagrangian<E>(
        &mut self,
        bus: &Bus<'_, E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        at: &MovedTo<'_>,
        of: &OwnRoot<'_>,
        correlation: impl FnOnce(&GpuResources, [Part<'_, f64>; 3]) -> Result<f64>,
    ) -> Result<QdTerms> {
        let s = bus.shared;
        let (m, dim) = (s.water.n_mo, s.dim());
        self.upload(s, held, at.b_rows, at.c, at.roots)?;
        let side = self.cas_side(bus, held, p, at.roots, &of.multipliers, of.dynamic)?;
        let own = fb_core::dense::matmul(at.c, of.frame, s.dims.n_ao, m, m);
        self.upload(s, held, at.b_rows, &own, at.roots)?;
        let mut alone = vec![0.0; self.roots];
        alone[of.root] = 1.0;
        let own = self.fock_at(bus, held, p, &alone)?;
        let phi = (own.fock.iter().zip(of.multipliers.zc))
            .map(|(f, z)| f * z)
            .sum();
        let at = [
            part(&self.h_mo, 0, m * m),
            part(&self.b_mo, 0, s.dims.n_aux * m * m),
            part(&self.vectors, of.root * dim, dim),
        ];
        Ok(QdTerms {
            e_cas: side.energies[of.root],
            e_corr: correlation(held.gpu(0), at)?,
            orbital: side.orbital,
            ci: side.ci,
            pairs: side.pairs,
            phi,
        })
    }
}

/// PC's floor at [`Sa`]'s points, of S's largest eigenvalue: 2e-2, not
/// [`PC_FLOOR`]. Over the five roots' (SA2's two, SA3's three) eight
/// classes S's spectra together are dense from 1e-7 to 1e-1: at every floor
/// scanned from 1e-7 to 1e-1 some class's largest dropped mode or smallest
/// kept one is within 1.3× of it, but at 2e-2, where the nearest are
/// 1.9× under it and 2.7× over it. At 1e-5 root 2 of SA3 drops a Sir mode
/// at 0.94 of the floor and keeps one at 1.09, and a step of 2⁻¹¹ along its
/// CI lifts the first over it. So no floor here is an order clear of the
/// next mode, and the counts' constancy over every stencil, which the
/// stationarity's generator asserts, is what holds it. A
/// stationarity check differentiates the functional at its floor, so any
/// floor the counts hold still at serves.
pub(crate) const SA_PC_FLOOR: f64 = 2e-2;

/// [`qd_walk`] at PC's `floor` in place of [`PC_FLOOR`].
#[expect(
    clippy::too_many_arguments,
    reason = "qd_adjoint's walk, PC's ends and the floor"
)]
pub(crate) fn qd_walk_at<H>(
    floor: f64,
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    w: &[f64],
    qd: &fb_mrpt::nevpt2::qd_adjoint::QdBuilt<'_>,
    bars: &mut [fb_mrpt::nevpt2::sc_adjoint::EnergyBars<'_>],
    lambda: (&mut fb_core_gpu::device::PartMut<'_, f64>, usize),
    handoff: &mut fb_mrpt::nevpt2::qd_adjoint::Handoff<'_>,
    host: &mut Option<H>,
    scratch: &mut fb_core_gpu::device::PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<()>
where
    H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
{
    let (blocks, pairs) = (qd.blocks(), qd.pairs());
    match contraction {
        Contraction::Sc => {
            fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint(
                gpu, &f.counts, &blocks, &pairs, w, BATCH, bars, lambda, handoff, host, scratch,
            )?;
        }
        Contraction::Pc => {
            fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                w,
                BATCH,
                floor,
                bars,
                lambda,
                handoff,
                (host, host_info),
                scratch,
                info,
            )?;
        }
    }
    Ok(())
}
