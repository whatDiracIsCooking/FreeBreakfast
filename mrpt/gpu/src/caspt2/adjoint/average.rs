//! Evaluates XMS's functional over a state average ([`xms_energy`];
//! `docs/caspt2_gradient.md`, "The multistate functional").
//!
//! ```text
//! f^SA   = F^I + F^A(Σ_r w_r γ_r)      ε its diagonal
//! F_IJ   = ⟨I|F̂|J⟩ = U φ Uᵀ            |Ĩ⟩ = Σ_J |J⟩ U_JI
//! R_IJ   = ⟨I|J⟩ E_c + Σ_tu F^I_tu γ^IJ_tu + ½ Σ_tuvw (tu|vw) Γ^IJ_tuvw
//! E[W]   = Σ_IJ W_IJ [(Uᵀ R U)_IJ + C_IJ]
//! ```
//!
//! [`xms_energy`] runs [`energy`](super::energy)'s stages with f^SA in
//! every state's H0: the orbitals' arrays once, then each rotated state's
//! RDMs and solve and its couplings C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ to the others
//! ([`couplings`]), C_JJ its reported E2.
//!
//! - **R is a function of `(h, B, c)`**, never diag(E):
//!   E_c = Σ_i (h_ii + F^I_ii) is the core's energy and ⟨I|J⟩ the
//!   vectors' overlap, so R_IJ is c_Iᵀ H c_J at any vectors.
//!   F's core term is on its diagonal alone, as δ_IJ, which moves no U.
//! - **W is no input of the forward**: one run serves every W
//!   ([`XmsEnergy::value`]), and the weights are read by γ_SA alone.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, scratch_len, trans_rdm12};
use fb_ci::sigma::Layout;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, blas_extent, part,
    part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::stages::{Stages, inputs_of, orbital_lens};
use super::{Ends, Functional, Point};
use crate::caspt2::solve::down;
use crate::caspt2::xms::class_orders;
use crate::caspt2::{
    Canonical, EffectiveHamiltonian, Options, Solution, Space, average_dm1, couplings,
    couplings_scratch, effective_hamiltonian, model_dm1, model_dm1_len, model_fock, rotate,
    rotation,
};

/// XMS's functional at a point, on the host, with what its adjoint reads
/// of the average.
pub struct XmsEnergy {
    /// The model Fock's eigenvalues φ, ascending.
    pub model: Vec<f64>,
    /// U, row-major `U[J n + I]`: input root J in rotated state I.
    pub rotation: Vec<f64>,
    /// Each rotated state's solve: its amplitudes and bases.
    pub states: Vec<Solution>,
    /// `(Uᵀ R U)_IJ + C_IJ`, `n²` row-major, C as it is.
    pub unsymmetrized: Vec<f64>,
    /// H_eff, C symmetrized, with its eigenpairs.
    pub heff: EffectiveHamiltonian,
    /// f^SA's diagonal and f_tu.
    pub(super) canonical: Canonical,
    /// Every γ^IJ of the input roots, [`model_dm1`]'s.
    pub(super) gammas: Vec<f64>,
}

impl XmsEnergy {
    /// E\[W\] at `w`, `n²`, symmetric over the rotated states.
    #[debug_requires(eq!(w.len(), self.unsymmetrized.len()), "W is n × n")]
    #[must_use]
    pub fn value(&self, w: &[f64]) -> f64 {
        w.iter().zip(&self.unsymmetrized).map(|(w, h)| w * h).sum()
    }

    /// f^SA over every orbital, `n_mo²` of the `arrays` [`xms_energy`]
    /// wrote, with its diagonal and f_tu.
    pub(in crate::caspt2) fn fock<'a>(
        &'a self,
        space: &Space,
        arrays: &'a impl DeviceSlice<f64>,
    ) -> (&'a Canonical, Part<'a, f64>) {
        (
            &self.canonical,
            inputs_of(space, arrays, &self.canonical, 0.0).fock,
        )
    }

    /// What the model Fock was built from: f^SA's f_tu and every γ^IJ, in
    /// [`ModelFock`](crate::caspt2::xms_adjoint::ModelFock)'s layouts.
    pub(in crate::caspt2) fn model_inputs(&self) -> (&[f64], &[f64]) {
        (&self.canonical.f_act, &self.gammas)
    }
}

impl Functional {
    /// The device doubles of the arrays [`xms_energy`] writes over `roots`
    /// roots of `n_det` determinants: [`Functional::arrays_len`]'s, whose
    /// state's run is the last state's when it returns, then the rotated
    /// roots side by side.
    #[must_use]
    pub fn xms_arrays_len(&self, roots: usize, n_det: usize) -> usize {
        self.arrays_len() + roots * n_det
    }

    /// The `(device, pinned)` doubles of scratch [`xms_energy`] takes over
    /// `roots` roots: the largest of [`Functional::energy_scratch`]'s, the
    /// couplings', the transition densities' and R's.
    ///
    /// # Errors
    /// [`Functional::energy_scratch`]'s.
    pub fn xms_scratch(
        &self,
        roots: usize,
        n_det: usize,
        width: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<(usize, usize)> {
        let (counts, nn) = (&self.space.counts, roots * roots);
        let (a2, a4) = (counts.act.pow(2), counts.act.pow(4));
        let work = syevd_lwork(class_orders(counts), &mut lwork)?;
        let (device, pinned) = self.energy_scratch(n_det, width, lwork)?;
        let (pair, pair_pinned) = couplings_scratch(&self.space, n_det, Parity::None, work)?;
        let gammas = model_dm1_len(roots, counts.act);
        let ci = scratch_len(counts.act, n_det);
        let device = device
            .max(pair)
            .max(gammas + ci)
            .max(nn)
            .max(a4 + a2 + a4 + ci);
        Ok((device, pinned.max(pair_pinned).max(gammas).max(nn).max(a4)))
    }
}

/// Evaluates XMS's functional at `at`, whose vectors are the average's
/// roots side by side, on `gpu`'s stream.
///
/// f^SA is [`energy`](super::energy)'s f at the average's density, in every
/// rotated state's H0, and R_IJ = ⟨I|H|J⟩ is built from `(h, B, c)` with no
/// nuclear repulsion, a constant the caller adds to H_eff's diagonal. U's
/// columns are signed as [`rotation`]'s, so a caller that holds one W at
/// two points fixes the second's signs to the first's.
///
/// `weights` holds one weight a root, of any sum; γ_SA alone reads them.
/// `arrays` holds [`Functional::xms_arrays_len`] doubles, and `ends`
/// [`Functional::xms_scratch`]'s. Each state's solve stops at `options`,
/// as [`energy`](super::energy)'s.
///
/// # Errors
/// [`rotation`]'s `Numerical` for a degenerate pair of φ;
/// [`energy`](super::energy)'s and [`couplings`]' for a rotated state,
/// which the context names; an enqueue's or a read's failure.
///
/// # Panics
/// If a host end is not home: an earlier read failed and took it.
#[debug_requires(le!(1, f.space.counts.act), "an active space")]
#[debug_requires(
    eq!(at.h.len(), f.space.n_mo().pow(2))
        && eq!(at.b.len(), f.space.n_mo().pow(2) * f.space.counts.aux),
    "h is n_mo², B n_mo² n_aux"
)]
#[debug_requires(
    eq!(at.alpha.n_orbitals(), f.space.counts.act)
        && eq!(at.beta.n_orbitals(), f.space.counts.act)
        && at.alpha.dimensions().is_none(),
    "the strings are a CAS's over the active orbitals"
)]
#[debug_requires(
    le!(1, weights.len()) && eq!(at.vectors.len() % weights.len(), 0),
    "one vector a weight"
)]
#[debug_requires(
    le!(f.arrays_len() + at.vectors.len(), arrays.len()),
    "arrays holds every array"
)]
#[track_caller]
pub fn xms_energy<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    at: &Point<'_>,
    weights: &[f64],
    options: &Options,
    arrays: &mut impl DeviceSliceMut<f64>,
    ends: Ends<'_, H, I, impl DeviceSliceMut<f64>, impl DeviceSliceMut<i32>>,
) -> Result<XmsEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = weights.len();
    let n_det = at.vectors.len() / n;
    let mut stages = Stages {
        gpu,
        f,
        options,
        ends,
    };
    let (mut arrays, mut rest) = split_at_mut(arrays, f.arrays_len());
    let mut rotated = part_mut(&mut rest, 0, n * n_det);

    let average = stages.average(at, weights, &mut arrays, &mut rotated)?;

    // Each rotated state's solve, then its column of C.
    let mut c: Vec<f64> = std::iter::repeat_n(0.0, n * n).collect();
    let states = (0..n)
        .map(|j| {
            stages
                .state(at, &rotated, j, &average.canonical, &mut arrays, &mut c)
                .map_err(|e: Error| e.with_context(format!("caspt2 state {j}")))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(average.energy(states, &c))
}

/// What the average's orbitals give before any state is solved.
pub(super) struct Average {
    /// f^SA's diagonal and f_tu.
    canonical: Canonical,
    /// Every γ^IJ.
    gammas: Vec<f64>,
    /// φ.
    model: Vec<f64>,
    /// U.
    u: Vec<f64>,
    /// R over the input roots.
    r: Vec<f64>,
}

impl Average {
    /// H_ĨĨ = (Uᵀ R U)_II.
    pub(super) fn diagonal(&self) -> Vec<f64> {
        let n = self.model.len();
        let of =
            |i: usize, jk: usize| self.u[(jk / n) * n + i] * self.r[jk] * self.u[(jk % n) * n + i];
        (0..n)
            .map(|i| (0..n * n).map(|jk| of(i, jk)).sum())
            .collect()
    }

    /// The functional's value from the rotated states' solves and `c`, C.
    pub(super) fn energy(self, states: Vec<Solution>, c: &[f64]) -> XmsEnergy {
        let heff = effective_hamiltonian(&self.r, &self.u, c);
        XmsEnergy {
            model: self.model,
            rotation: self.u,
            states,
            unsymmetrized: heff.reference.iter().zip(c).map(|(r, c)| r + c).collect(),
            heff,
            canonical: self.canonical,
            gammas: self.gammas,
        }
    }
}

impl<H, I, S, N> Stages<'_, H, I, S, N>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    /// The average's orbitals' arrays at `at` and `weights` into `arrays`,
    /// U and R, and the rotated roots into `rotated`.
    #[track_caller]
    pub(super) fn average(
        &mut self,
        at: &Point<'_>,
        weights: &[f64],
        arrays: &mut impl DeviceSliceMut<f64>,
        rotated: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Average> {
        let n = weights.len();
        let gammas = self.gammas(at, n)?;
        let canonical = self.orbitals(at, &average_dm1(&gammas, weights), arrays)?;
        let (model, u) = rotation(&model_fock(&canonical, &gammas, n), n)?;
        let up = rotate(
            self.gpu,
            (n, at.vectors.len() / n),
            &u,
            fb_mcscf::home(self.ends.host, "caspt2 functional's"),
            self.ends.scratch,
            &at.vectors,
            rotated,
        )?;
        *self.ends.host = Some(turn_read!(up)?);
        let r = self.reference(at, &gammas, n, arrays)?;
        Ok(Average {
            canonical,
            gammas,
            model,
            u,
            r,
        })
    }

    /// Every γ^IJ of `at`'s `n` roots, [`model_dm1`]'s.
    #[track_caller]
    pub(super) fn gammas(&mut self, at: &Point<'_>, n: usize) -> Result<Vec<f64>> {
        let len = model_dm1_len(n, self.f.space.counts.act);
        let (mut dm1, mut work) = split_at_mut(self.ends.scratch, len);
        let (gammas, end) = model_dm1(
            self.gpu,
            (at.alpha, at.beta),
            Layout::Full,
            (n, at.vectors.len() / n),
            &at.vectors,
            &mut dm1,
            &mut work,
            fb_mcscf::home(self.ends.host, "caspt2 functional's"),
        )?;
        *self.ends.host = Some(end);
        Ok(gammas)
    }

    /// Rotated state `j`'s RDMs and solve over the orbitals' run of
    /// `arrays`, whose Fock's diagonal and f_tu are `canonical`, and column
    /// `j` of C into `c`.
    #[track_caller]
    pub(super) fn state(
        &mut self,
        at: &Point<'_>,
        rotated: &impl DeviceSlice<f64>,
        j: usize,
        canonical: &Canonical,
        arrays: &mut impl DeviceSliceMut<f64>,
        c: &mut [f64],
    ) -> Result<Solution> {
        let n = c.len().isqrt();
        let n_det = rotated.len() / n;
        let ket = Point {
            vectors: part(rotated, j * n_det, n_det),
            ..*at
        };
        let gamma = self.rdms(&ket, arrays)?;
        let e0 = canonical.e0(&gamma);
        let solution = self.solve(&ket, canonical, e0, arrays)?;
        c[j * n + j] = solution.e2;
        for i in (0..n).filter(|&i| i != j) {
            let bra = part(rotated, i * n_det, n_det);
            let classes = couplings(
                self.gpu,
                &inputs_of(&self.f.space, arrays, canonical, e0),
                ((at.alpha, at.beta), at.parity),
                (&bra, &ket.vectors),
                &solution,
                self.ends.host,
                self.ends.host_info,
                self.ends.scratch,
                self.ends.info,
            )?;
            c[i * n + j] = classes.iter().sum();
        }
        Ok(solution)
    }

    /// R_IJ = ⟨I|H|J⟩ over `at`'s `n` roots, `n²`, from `gammas`, the
    /// pairs' γ, and the F^I and B_aa of `arrays`.
    #[track_caller]
    fn reference(
        &mut self,
        at: &Point<'_>,
        gammas: &[f64],
        n: usize,
        arrays: &impl DeviceSlice<f64>,
    ) -> Result<Vec<f64>> {
        let (gpu, space, n_det) = (self.gpu, &self.f.space, at.vectors.len() / n);
        let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
        let (a2, a4) = (a * a, a.pow(4));
        let extent = |x| blas_extent("caspt2 functional: R's operands", x);
        let (rows, roots) = (extent(n_det)?, extent(n)?);
        let (aux, pairs) = (extent(space.counts.aux)?, extent(a2)?);

        // E_c and F^I_tu, and the roots' overlap.
        let [inactive, fock, f_act, b_aa, ..] = orbital_lens(space);
        let core = down(gpu, self.ends.host, &at.h)?;
        let inactive_at = down(gpu, self.ends.host, &part(arrays, 0, inactive))?;
        let e_core: f64 = (0..nc)
            .map(|i| core[i * (m + 1)] + inactive_at[i * (m + 1)])
            .sum();
        let one = |tu: usize| inactive_at[(nc + tu / a) * m + nc + tu % a];
        let mut s = part_mut(self.ends.scratch, 0, n * n);
        let c = &at.vectors;
        gpu.gemm(
            OP_T, OP_N, roots, roots, rows, 1.0, c, rows, c, rows, 0.0, &mut s, roots,
        )?;
        let overlap = down(gpu, self.ends.host, &s)?;

        // (tu|vw), and each pair's Γ against it.
        let (mut eri, mut rest) = split_at_mut(self.ends.scratch, a4);
        let (mut gamma, mut rest) = split_at_mut(&mut rest, a2);
        let (mut gamma2, mut work) = split_at_mut(&mut rest, a4);
        let b = part(arrays, inactive + fock + f_act, b_aa);
        gpu.gemm(
            OP_T, OP_N, pairs, pairs, aux, 1.0, &b, aux, &b, aux, 0.0, &mut eri, pairs,
        )?;
        let eri = down(gpu, self.ends.host, &eri)?;
        let mut r: Vec<f64> = std::iter::repeat_n(0.0, n * n).collect();
        for (i, j) in (0..n).flat_map(|i| (i..n).map(move |j| (i, j))) {
            trans_rdm12(
                gpu,
                (at.alpha, at.beta),
                Layout::Full,
                &part(c, i * n_det, n_det),
                &part(c, j * n_det, n_det),
                &mut gamma,
                &mut gamma2,
                &mut work,
            )?;
            let two = down(gpu, self.ends.host, &gamma2)?;
            let pair = &gammas[(i * n + j) * a2..(i * n + j + 1) * a2];
            let active: f64 = pair.iter().enumerate().map(|(tu, g)| one(tu) * g).sum();
            let repulsion: f64 = two.iter().zip(&eri).map(|(d, g)| d * g).sum();
            let h = overlap[i * n + j] * e_core + active + 0.5 * repulsion;
            (r[i * n + j], r[j * n + i]) = (h, h);
        }
        Ok(r)
    }
}
