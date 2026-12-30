//! Folds root pairs into a functional: a symmetric combination's transition
//! RDMs, and a state average's root-pair multipliers.
//!
//! **A symmetric combination** of transition functionals, the
//! Hellmann–Feynman term of `Σ_rs P_rs ⟨c_r|H|c_s⟩` at ω = 0, joins the
//! same pass ([`Tenants::with_adjoint`]'s `pairs`): the functional's RDMs
//! gain `Σ_rs P_rs (γ^rs, Γ^rs)`, each pair's symmetrized `trans_rdm12`
//! folded on the host, and nothing else changes, so the functional is
//! linear in P and [`Tenants::coupling`] is its one-hot. A QD state's
//! root-pair multipliers ζ ([`Tenants::root_pairs`],
//! `docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian") ride
//! in it beside the state's mix; [`Tenants::pair_rdms`] leaves the same
//! fold on the device for its orbital gradient ζ·g. A combination of
//! couplings' numerators ([`crate::nac`]) is the same fold at ω = 0,
//! [`Tenants::combination`], with no extra adjoint and the occupied store.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::state_specific::whole;
use super::{GPU0, Tenants};
use crate::root_rotation::GAP_FLOOR;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32};

impl Tenants<'_> {
    /// The multipliers that hold a state average's roots apart
    /// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian";
    /// `cpp-final:src/mcscf/gradient`'s `root_pair_multipliers`), from a
    /// functional's raw CI adjoint `y_bar`, ȳ_r = ∂F/∂c_r unprojected, laid
    /// out as `roots` (`n_roots` vectors in the full layout, side by side),
    /// both on gpu0, at the roots' `weights` and `energies`. For each pair
    /// r < s, in [`rotating_pairs`]' order:
    ///
    /// ```text
    /// τ_sr = c_s·ȳ_r − c_r·ȳ_s            ∂F along c_r → c_r + θ c_s, c_s → c_s − θ c_r
    /// ζ_sr = −τ_sr / (E_s − E_r)          a pair of equal weights; 0 at a rotating pair
    /// ```
    ///
    /// `tau` takes every pair's τ: at a rotating pair it is the block
    /// solve's rotation row b_Θ as it is, which the solve divides into
    /// t_sr = τ_sr / (2 (w_r − w_s)). At an equal pair ζ is the multiplier
    /// of ⟨c_s|H|c_r⟩ = 0 that makes the Lagrangian stationary along the
    /// pair's rotation, τ_sr + ζ_sr (E_s − E_r) = 0. Its terms are ζ·g, the
    /// transition orbital gradient ([`crate::nac::transition_gradient`]) at
    /// [`Self::pair_rdms`]' fold of ζ, and the Hellmann–Feynman term of
    /// Σ ζ_sr ⟨c_s|H|c_r⟩, [`Self::with_adjoint`] at ζ's combination (ζ_sr
    /// at `r + n_roots s`). τ is one gemm of the roots against ȳ, read back.
    ///
    /// # Errors
    /// `Numerical` naming both roots for a pair of equal weights under
    /// 1e-8 hartree apart, before anything is enqueued: ζ divides by the
    /// gap, and at a degenerate pair the state's gradient does not exist;
    /// an enqueue's, a gemm's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end of the
    /// tenants with it.
    #[debug_requires(
        le!(2, weights.len()) && le!(weights.len(), self.roots.1) && eq!(energies.len(), weights.len()),
        "two roots at least, as many as the tenants were laid out for at most, an energy a root"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(roots.len(), weights.len() * self.roots.2)
            && eq!(y_bar.len(), roots.len()),
        "the roots and ȳ are a vector a root, their length a 32-bit extent"
    )]
    #[debug_requires(
        eq!(tau.len(), weights.len() * (weights.len() - 1) / 2) && eq!(zeta.len(), tau.len()),
        "τ and ζ are one a pair"
    )]
    pub fn root_pairs(
        &mut self,
        held: &mut Held<'_>,
        (roots, y_bar): (Part<'_, f64>, Part<'_, f64>),
        (weights, energies): (&[f64], &[f64]),
        (tau, zeta): (&mut [f64], &mut [f64]),
    ) -> Status {
        let n_roots = weights.len();
        degenerate_pairs(weights, energies)?;
        let gpu = held.gpu(GPU0);
        // M_ij = c_i·ȳ_j, n_roots × n_roots, within Θ's tenant.
        let (ri, li) = (as_i32(n_roots)?, as_i32(self.roots.2)?);
        let mut overlaps = part_mut(&mut self.theta, 0, n_roots * n_roots);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            li,
            1.0,
            &roots,
            li,
            &y_bar,
            li,
            0.0,
            &mut overlaps,
            ri,
        )?;
        let io = self.h_io.take().expect("the host end is home");
        let io = turn_read!(gpu.stream().download(io, &overlaps)?)?;
        let split = split_pairs(&io[..n_roots * n_roots], (weights, energies), (tau, zeta));
        self.h_io = Some(io);
        split
    }

    /// The symmetric combination's RDMs Σ_rs P_rs (γ^rs, Γ^rs) into
    /// `gamma` (`n_act²`) and `gamma2` (`n_act⁴`) on gpu0, (γ^rs, Γ^rs) the
    /// pair's symmetrized transition RDMs (`fb_ci::rdm::trans_rdm12`, at
    /// (r, r) root r's own), `pairs` the matrix P, `n_roots × n_roots`
    /// column-major, `P_rs` at `r + n_roots s`: the RDMs
    /// [`Self::with_adjoint`]'s combination takes, at which a caller's
    /// [`crate::fock::build`] and [`crate::nac::transition_gradient`] give
    /// its orbital gradient Σ P_rs g^(rs), ζ·g at ζ's. Each pair of a
    /// nonzero coefficient is one `trans_rdm12` and one read, summed on the
    /// host in P's order, then one upload.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end of the
    /// tenants with it.
    #[debug_requires(
        le!(1, roots.len() / self.roots.2.max(1))
            && le!(roots.len() / self.roots.2.max(1), self.roots.1)
            && eq!(roots.len() % self.roots.2.max(1), 0),
        "the roots are whole vectors, as many as the tenants were laid out for at most"
    )]
    #[debug_requires(
        eq!(pairs.len(), (roots.len() / self.roots.2.max(1)).pow(2)),
        "P is a matrix over the roots"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.2.pow(2)) && eq!(gamma2.len(), self.shape.2.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    pub fn pair_rdms(
        &mut self,
        held: &mut Held<'_>,
        (sets, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        pairs: &[f64],
        (gamma, gamma2): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    ) -> Status {
        let (a, dim) = (self.shape.2, self.roots.2);
        let gpu = held.gpu(GPU0);
        let (gl, rest) = self.h_work.split_at_mut(a * a);
        let g2l = &mut rest[..a.pow(4)];
        gl.fill(0.0);
        g2l.fill(0.0);
        let mut rdm = RdmTenants {
            gamma: &mut whole(&mut self.gamma),
            gamma2: &mut whole(&mut self.gamma2),
            scratch: &mut whole(&mut self.rdm),
        };
        let mut io = self.h_io.take().expect("the host end is home");
        let vectors = Vectors {
            alpha: sets.0,
            beta: sets.1,
            of: &roots,
        };
        let mut sums = HostRdms {
            gamma: &mut *gl,
            gamma2: &mut *g2l,
        };
        io = fold_pairs(
            gpu,
            &vectors,
            dim,
            Combination::Matrix(pairs),
            &mut rdm,
            io,
            &mut sums,
        )?;
        io[..a * a].copy_from_slice(gl);
        io = turn_read!(gpu.stream().upload(&mut part_mut(gamma, 0, a * a), io)?)?;
        io[..a.pow(4)].copy_from_slice(g2l);
        io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(gamma2, 0, a.pow(4)), io)?
        )?;
        self.h_io = Some(io);
        Ok(())
    }
}

/// The pairs whose symmetrized transition RDMs a functional takes: none, a
/// coupling's one at coefficient 1, or a symmetric combination's matrix
/// `P`, `n_roots × n_roots` column-major, `P_rs` at `r + n_roots s`.
#[derive(Clone, Copy)]
pub(super) enum Combination<'p> {
    None,
    One(usize, usize),
    Matrix(&'p [f64]),
}

impl<'p> Combination<'p> {
    /// Each pair `(r, s)` of a nonzero coefficient, with it, in the
    /// matrix's order.
    fn each(self, n_roots: usize) -> impl Iterator<Item = (usize, usize, f64)> + 'p {
        let one = match self {
            Combination::One(bra, ket) => Some((bra, ket, 1.0)),
            _ => None,
        };
        let matrix: &'p [f64] = match self {
            Combination::Matrix(p) => p,
            _ => &[],
        };
        one.into_iter().chain(
            (matrix.iter().enumerate())
                .filter(|(_, p)| **p != 0.0)
                .map(move |(at, &p)| (at % n_roots, at / n_roots, p)),
        )
    }
}

/// The CI vectors an RDM is taken of, side by side on gpu0, over their
/// string sets.
pub(super) struct Vectors<'v, 's, V> {
    pub(super) alpha: &'v DeviceStringSet<'s>,
    pub(super) beta: &'v DeviceStringSet<'s>,
    pub(super) of: &'v V,
}

/// The step's device γ and Γ and the RDMs' scratch, which each RDM is
/// formed in.
pub(super) struct RdmTenants<'t, 'b> {
    pub(super) gamma: &'t mut PartMut<'b, f64>,
    pub(super) gamma2: &'t mut PartMut<'b, f64>,
    pub(super) scratch: &'t mut PartMut<'b, f64>,
}

/// The host's γ (`n_act²`) and Γ (`n_act⁴`) that the device's RDMs are
/// read back and added into.
pub(super) struct HostRdms<'h> {
    pub(super) gamma: &'h mut [f64],
    pub(super) gamma2: &'h mut [f64],
}

/// Σ_rs P_rs (γ^rs, Γ^rs) of `combination` added into `into` on the host:
/// each pair's symmetrized `trans_rdm12` of `roots`, `dim` elements a
/// root, into the step's device γ and Γ, read back through `io` and added
/// at its coefficient.
pub(super) fn fold_pairs<'a>(
    gpu: &GpuResources,
    roots: &Vectors<'_, '_, impl DeviceSlice<f64>>,
    dim: usize,
    combination: Combination<'_>,
    device: &mut RdmTenants<'_, '_>,
    mut io: PinnedScratch<'a, f64>,
    into: &mut HostRdms<'_>,
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (into.gamma.len(), into.gamma2.len());
    for (r, s, p) in combination.each(roots.of.len() / dim) {
        rdm::trans_rdm12(
            gpu,
            (roots.alpha, roots.beta),
            CiLayout::Full,
            &part(roots.of, r * dim, dim),
            &part(roots.of, s * dim, dim),
            &mut part_mut(device.gamma, 0, a2),
            &mut part_mut(device.gamma2, 0, a4),
            device.scratch,
        )?;
        io = add_read(gpu, device, io, into, p)?;
    }
    Ok(io)
}

/// The pairs r < s of `n` roots, in [`rotating_pairs`]' order.
fn root_pairs_of(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |r| (r + 1..n).map(move |s| (r, s)))
}

/// [`Tenants::root_pairs`]' refusal: a pair of equal weights under
/// [`GAP_FLOOR`] apart, or whose gap is not finite, naming both roots.
fn degenerate_pairs(weights: &[f64], energies: &[f64]) -> Status {
    for ((r, s), rotates) in root_pairs_of(weights.len()).zip(rotating_pairs(weights)) {
        let gap = energies[s] - energies[r];
        if !rotates && (!gap.is_finite() || gap.abs() < GAP_FLOOR) {
            return Err(Error::numerical(format!(
                "mcscf gradient: roots {r} and {s}, of equal weights, are {:.3e} hartree apart, \
                 under {GAP_FLOOR:.0e}: ζ divides by their gap, and at a degenerate pair the \
                 state's gradient does not exist",
                gap.abs()
            )));
        }
    }
    Ok(())
}

/// τ and ζ of [`Tenants::root_pairs`] from the overlaps `M_ij = c_i·ȳ_j`
/// at `i + R j`, each a pair's in [`rotating_pairs`]' order.
///
/// # Errors
/// `Numerical` naming both roots of a pair of equal weights under
/// [`GAP_FLOOR`] apart, or whose gap is not finite.
#[debug_requires(
    eq!(energies.len(), weights.len()) && le!(weights.len() * weights.len(), overlaps.len()),
    "an energy a root, and the overlaps hold R × R"
)]
#[debug_requires(
    le!(rotating_pairs(weights).count(), tau.len())
        && le!(rotating_pairs(weights).count(), zeta.len()),
    "τ and ζ hold a slot a pair r < s"
)]
pub fn split_pairs(
    overlaps: &[f64],
    (weights, energies): (&[f64], &[f64]),
    (tau, zeta): (&mut [f64], &mut [f64]),
) -> Status {
    degenerate_pairs(weights, energies)?;
    let n = weights.len();
    let pairs = root_pairs_of(n).zip(rotating_pairs(weights));
    for (at, ((r, s), rotates)) in pairs.enumerate() {
        tau[at] = overlaps[s + n * r] - overlaps[r + n * s];
        zeta[at] = if rotates {
            0.0
        } else {
            -tau[at] / (energies[s] - energies[r])
        };
    }
    Ok(())
}

/// The RDMs of `vectors` at the weights `at` into the step's device γ and
/// Γ, read back through `io` and added, times `scale`, into `into`.
pub(super) fn rdm_into<'a>(
    gpu: &GpuResources,
    vectors: &Vectors<'_, '_, impl DeviceSlice<f64>>,
    at: &[f64],
    device: &mut RdmTenants<'_, '_>,
    io: PinnedScratch<'a, f64>,
    into: &mut HostRdms<'_>,
    scale: f64,
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (into.gamma.len(), into.gamma2.len());
    let rows = vectors.of.len() / at.len();
    rdm::rdm12(
        gpu,
        (vectors.alpha, vectors.beta),
        CiLayout::Full,
        at,
        &part(vectors.of, 0, rows * at.len()),
        &mut part_mut(device.gamma, 0, a2),
        &mut part_mut(device.gamma2, 0, a4),
        device.scratch,
    )?;
    add_read(gpu, device, io, into, scale)
}

/// The step's device γ and Γ read back through `io` and added, times
/// `scale`, into `into`.
fn add_read<'a>(
    gpu: &GpuResources,
    device: &RdmTenants<'_, '_>,
    io: PinnedScratch<'a, f64>,
    into: &mut HostRdms<'_>,
    scale: f64,
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (into.gamma.len(), into.gamma2.len());
    let io = turn_read!(gpu.stream().download(io, &part(&*device.gamma2, 0, a4))?)?;
    for (to, from) in into.gamma2.iter_mut().zip(&io[..a4]) {
        *to += scale * from;
    }
    let io = turn_read!(gpu.stream().download(io, &part(&*device.gamma, 0, a2))?)?;
    for (to, from) in into.gamma.iter_mut().zip(&io[..a2]) {
        *to += scale * from;
    }
    Ok(io)
}
