//! Pulay DIIS on a Fock matrix, the extrapolation of `fb_steps::ScfStep`'s
//! loop, and with an [`EnergyRing`] EDIIS blended with it: the host's
//! cursor over the ring of held pairs, and the device half, the ring
//! itself, a tenant of a step's scratch.
//!
//! One step, on the GPU's stream: F and its residual, scaled, into the
//! ring's column the cursor names; the Gram of the held residuals; the
//! bordered solve for the coefficients; and `F* = Σ c_i F_i`. Under two
//! pairs it is F itself. The solve's flag says whether the subspace was
//! singular; the host reads it and restarts the cursor at the residual's
//! scale. With the energy half, the same step also files the turn's D and
//! E beside F, the new row and column of `tr(F_i D_j)`, and the EDIIS
//! solve over the same history, which blends its coefficients into the
//! CDIIS ones before `F*` is formed: solves over one history, one cursor.
//! An open shell's half files both spins' densities and Fock matrices
//! ([`Spins::Open`]), its traces summed over the spins, since the F it
//! extrapolates is not the one its energy is taken over.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};

use super::{FB_DIIS_SOLVE_MAX_DIM, diis_solve, ediis_solve};
use fb_core_gpu::device::{OP_N, OP_T};

/// The DIIS cursor: host state of one body. The history itself is a
/// [`DiisRing`] of the step's scratch and lives exactly as long as the
/// body.
pub struct Diis {
    cap: usize,
    size: usize,
    head: usize,
    scale: f64,
}

/// What the cursor decided for one turn's step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiisTurn {
    /// The ring's column this turn's pair takes.
    slot: usize,
    /// The pairs held after it.
    held_pairs: usize,
    /// The ring's size.
    cap: usize,
    /// The residual's scale.
    scale: f64,
}

impl Diis {
    /// An empty ring of `cap` pairs at unit scale.
    #[requires(
        le!(1, cap) && le!(cap, FB_DIIS_SOLVE_MAX_DIM as usize - 1),
        "the ring is under the solve's largest order"
    )]
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            size: 0,
            head: 0,
            scale: 1.0,
        }
    }

    /// The ring emptied, its residuals scaled by `scale` from the next pair.
    pub fn reset(&mut self, scale: f64) {
        (self.size, self.head, self.scale) = (0, 0, scale);
    }

    /// The column the next pair takes, and the pairs held after it.
    pub fn advance(&mut self) -> DiisTurn {
        let (slot, held_pairs) = if self.size < self.cap {
            self.size += 1;
            (self.size - 1, self.size)
        } else {
            let slot = self.head;
            self.head = (self.head + 1) % self.cap;
            (slot, self.cap)
        };
        DiisTurn {
            slot,
            held_pairs,
            cap: self.cap,
            scale: self.scale,
        }
    }
}

/// The ring on one GPU, each part a tenant of the step's scratch.
///
/// It holds `cap` iterates (an SCF's Fock matrices, a CCSD
/// run's amplitudes) and their scaled residuals,
/// the Gram of the residuals, the solve's coefficients and its singular
/// flag.
pub struct DiisRing<'a> {
    /// The `cap` iterates, a column of
    /// [`extrapolate`](DiisRing::extrapolate)'s `len` each, column by
    /// column.
    pub iterates: DeviceScratch<'a, f64>,
    /// Their scaled residuals, the same shape.
    pub residuals: DeviceScratch<'a, f64>,
    /// The residuals' Gram, `cap × cap`.
    pub gram: DeviceScratch<'a, f64>,
    /// The solve's `cap` coefficients.
    pub coefficients: DeviceScratch<'a, f64>,
    /// The solve's singular flag, one.
    pub singular: DeviceScratch<'a, i32>,
    /// With EDIIS, the history's energy half; `None`, CDIIS alone.
    pub energy: Option<EnergyRing<'a>>,
}

/// The ring's energy half, which EDIIS solves over.
///
/// Beside each pair it holds the
/// densities its F was built from and its electronic energy, the `cap ×
/// cap` `tr(F_i D_j)` at `i + j cap`, the EDIIS coefficients and model
/// energy, and the blend's thresholds on the residual's Frobenius norm.
///
/// A closed shell's `F_i` are the pairs' own, its `D_i` the spinless D. An
/// open shell's pairs hold the Fock matrix it extrapolates, ROHF's Roothaan
/// matrix, which is no gradient of its energy, so the half keeps the spin
/// Fock matrices `(Fα_i, Fβ_i)` beside the spin densities `(Dα_i, Dβ_i)`,
/// and `tr(F_i D_j)` is `tr(Fα_i Dα_j) + tr(Fβ_i Dβ_j)`: the same model
/// energy over the stacked pair (the module doc of `fb_steps`' `scf`).
pub struct EnergyRing<'a> {
    /// The `cap` densities, column by column: `n²` each, or an open
    /// shell's `2n²`, Dα then Dβ.
    pub densities: DeviceScratch<'a, f64>,
    /// An open shell's `cap` spin Fock matrices, `2n²` each, Fα then Fβ;
    /// `None` for a closed shell, whose are the ring's iterates.
    pub spin_focks: Option<DeviceScratch<'a, f64>>,
    /// Their `cap` electronic energies.
    pub energies: DeviceScratch<'a, f64>,
    /// `tr(F_i D_j)`, `cap × cap`.
    pub traces: DeviceScratch<'a, f64>,
    /// The EDIIS solve's `cap` coefficients.
    pub coefficients: DeviceScratch<'a, f64>,
    /// The EDIIS solve's model energy, one.
    pub model: DeviceScratch<'a, f64>,
    /// Under this `‖e‖` the coefficients are CDIIS's.
    pub cdiis_below: f64,
    /// Above this `‖e‖` the coefficients are EDIIS's.
    pub ediis_above: f64,
}

/// What a turn files in the ring's energy half beside its pair: the
/// densities its F was built from and, for an open shell, the spin Fock
/// matrices its energy is taken over.
pub enum Spins<'s, D> {
    /// A closed shell's D, whose F is the pair's.
    Closed(&'s D),
    /// An open shell's `[Dα, Dβ]` and `[Fα, Fβ]`.
    Open([&'s D; 2], [&'s D; 2]),
}

impl<D> Spins<'_, D> {
    /// The spins filed: one or two.
    #[must_use]
    pub fn count(&self) -> usize {
        match self {
            Spins::Closed(_) => 1,
            Spins::Open(..) => 2,
        }
    }
}

impl DiisRing<'_> {
    /// The DIIS step over columns of `len` doubles, on the GPU's stream:
    /// `f` and the scaled `error` into the ring's column, the Gram of the
    /// held residuals, the bordered solve, and `F* = Σ c_i F_i` into
    /// `f_star`. A column is an SCF's Fock matrix, `len = n²` at `n` AOs,
    /// or any vector the caller extrapolates, a CCSD run's amplitudes
    /// `[t2, t1]` among them; with the energy half, each spin's F and D
    /// are `len` doubles too. With the energy
    /// half, `spins`, the densities `f` was built from (and an open shell's
    /// spin Fock matrices), and `energy[0]`, its electronic energy, into
    /// the column too, `tr(F_i D_j)`'s new row and column, and the EDIIS
    /// solve's blend into the coefficients before `F*`; without it the two
    /// are not read.
    ///
    /// # Errors
    /// A copy's, a BLAS call's or a solve's failure; with the energy half,
    /// [`Spins::Open`] at a half with no `spin_focks`.
    #[requires(
        fits_i32!(len.checked_mul(spins.count())),
        "each spin's column, stacked, is an i32"
    )]
    pub fn extrapolate<D: DeviceSlice<f64>>(
        &mut self,
        gpu: &GpuResources,
        len: usize,
        t: DiisTurn,
        (f, error): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (spins, energy): (Spins<'_, D>, &impl DeviceSlice<f64>),
        f_star: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n2 = len;
        let DiisTurn {
            slot,
            held_pairs,
            cap,
            scale,
        } = t;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "extrapolate's contract, and Diis::new's on the ring the turn is of"
        )]
        let (n2i, m, ld) = (n2 as i32, held_pairs as i32, cap as i32);
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.iterates, slot * n2, n2), f)?;
        gpu.geam(
            OP_N,
            OP_N,
            n2i,
            1,
            scale,
            error,
            n2i,
            0.0,
            error,
            n2i,
            &mut part_mut(&mut self.residuals, slot * n2, n2),
            n2i,
        )?;
        if let Some(e) = self.energy.as_mut() {
            e.file(gpu, len, t, &self.iterates, spins, energy)?;
        }
        if held_pairs >= 2 {
            gpu.gemm(
                OP_T,
                OP_N,
                m,
                m,
                n2i,
                1.0,
                &part(&self.residuals, 0, n2 * held_pairs),
                n2i,
                &part(&self.residuals, 0, n2 * held_pairs),
                n2i,
                0.0,
                &mut self.gram,
                ld,
            )?;
            diis_solve(
                gpu,
                held_pairs,
                cap,
                slot,
                &self.gram,
                &mut self.coefficients,
                &mut self.singular,
            )?;
            if let Some(e) = self.energy.as_mut() {
                ediis_solve(
                    gpu,
                    held_pairs,
                    cap,
                    slot,
                    &e.energies,
                    &e.traces,
                    &self.gram,
                    (scale, e.cdiis_below, e.ediis_above),
                    &mut self.coefficients,
                    &mut e.coefficients,
                    &mut e.model,
                )?;
            }
            gpu.gemv(
                OP_N,
                n2i,
                m,
                1.0,
                &part(&self.iterates, 0, n2 * held_pairs),
                n2i,
                &part(&self.coefficients, 0, held_pairs),
                0.0,
                f_star,
            )
        } else {
            gpu.stream().copy_device(f_star, f)?;
            gpu.stream().zero(&mut self.singular)
        }
    }
}

impl EnergyRing<'_> {
    /// The turn's `spins` and `energy[0]` into the ring's column, and the
    /// column's row and column of `tr(F_i D_j)` over the held pairs: F
    /// from `iterates`, whose column already holds the turn's, for a
    /// closed shell, and from `spin_focks` for an open one.
    fn file<D: DeviceSlice<f64>>(
        &mut self,
        gpu: &GpuResources,
        len: usize,
        t: DiisTurn,
        iterates: &impl DeviceSlice<f64>,
        spins: Spins<'_, D>,
        energy: &impl DeviceSlice<f64>,
    ) -> Status {
        let n2 = len;
        // One column's width: a spin's, or both spins' stacked.
        let w = n2 * spins.count();
        let slot = t.slot;
        gpu.stream().copy_device(
            &mut part_mut(&mut self.energies, slot, 1),
            &part(energy, 0, 1),
        )?;
        match spins {
            Spins::Closed(d) => {
                gpu.stream()
                    .copy_device(&mut part_mut(&mut self.densities, slot * w, w), d)?;
                traces(gpu, w, t, iterates, &self.densities, &mut self.traces)
            }
            Spins::Open(ds, fs) => {
                let Some(focks) = self.spin_focks.as_mut() else {
                    return Err(Error::unsupported(
                        "fb_recipes::diis: an open shell's EDIIS pair at a ring with no spin Fock \
                         matrices",
                    ));
                };
                for (s, (d, f)) in ds.into_iter().zip(fs).enumerate() {
                    let at = slot * w + s * n2;
                    gpu.stream()
                        .copy_device(&mut part_mut(&mut self.densities, at, n2), d)?;
                    gpu.stream().copy_device(&mut part_mut(focks, at, n2), f)?;
                }
                traces(gpu, w, t, &*focks, &self.densities, &mut self.traces)
            }
        }
    }
}

/// The turn's column's row and column of `tr(F_i D_j)` into `traces`, over
/// the held pairs' columns of width `w` in `focks` and `densities`: `tr(F_i
/// D_slot)`, the column, and `tr(F_slot D_j)`, the row at stride cap. Each
/// F and D is symmetric, so each trace is a dot of two `w` vectors, summed
/// over the spins a column stacks.
fn traces(
    gpu: &GpuResources,
    w: usize,
    t: DiisTurn,
    focks: &impl DeviceSlice<f64>,
    densities: &impl DeviceSlice<f64>,
    traces: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "extrapolate's contract, and Diis::new's on the ring the turn is of"
    )]
    let (wi, m, ld) = (w as i32, t.held_pairs as i32, t.cap as i32);
    let (slot, held, cap) = (t.slot, t.held_pairs, t.cap);
    gpu.gemm(
        OP_T,
        OP_N,
        m,
        1,
        wi,
        1.0,
        &part(focks, 0, w * held),
        wi,
        &part(densities, slot * w, w),
        wi,
        0.0,
        &mut part_mut(traces, slot * cap, held),
        ld,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        1,
        m,
        wi,
        1.0,
        &part(focks, slot * w, w),
        wi,
        &part(densities, 0, w * held),
        wi,
        0.0,
        &mut part_mut(traces, slot, (held - 1) * cap + 1),
        ld,
    )
}
