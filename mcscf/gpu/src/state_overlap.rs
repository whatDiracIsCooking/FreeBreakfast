//! Computes the overlaps between the roots of two CASSCF solutions, each
//! over its own basis, on gpu0.
//!
//! ```text
//! S_IJ = ⟨I(R)|J(R′)⟩
//! ```
//!
//! It is the port of `cpp-final:src/mcscf/overlap`, whose equations and
//! conventions are `docs/casscf_gradient.md`'s, "The overlaps of two
//! solutions": I is the bra solution's root and J the ket's, and no phase is
//! fixed.
//!
//! | Piece | Where |
//! |---|---|
//! | S from an overlap of the two sides' core and active orbitals and their CI vectors, with no basis: any orbital frame can call it | [`DeterminantTenants::determinant_overlaps`] |
//! | That orbital overlap, `C_braᵀ S^AO C_ket` over `fb_integrals_host::s_overlap::overlap_mixed_into`, then the first | [`Tenants::state_overlaps`] |
//!
//! The string determinants are the host's: they are m² determinants of the
//! order of a spin's electrons for its m strings, 924² of order 6 at
//! CAS(12,12), about 1e8 flops. What scales with the basis, and with the
//! determinants times the roots, is gemms on gpu0.
//!
//! **Its scratch is the caller's step scratch**, laid out by the spans and
//! carved once a call; the orbitals and the vectors are the caller's.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::StringSet;
use fb_core::dense::solve;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, OP_N, OP_T, Part, part, part_mut};
use fb_core_gpu::turn_read;
use fb_integrals_host::s_overlap::overlap_mixed_into;

use crate::as_i32;

/// The GPU the overlaps run on: the privileged one.
const GPU0: usize = 0;

/// The least `|det S_cc|` of the two cores' overlap taken: below it the
/// core orbitals are not carried into each other, and the active block with
/// the core eliminated is ill-conditioned (`docs/casscf_gradient.md`, "The
/// overlaps of two solutions").
const CORE_FLOOR: f64 = 1e-6;

/// The one determinant space the two solutions are over.
#[derive(Clone, Copy)]
pub struct Space<'a> {
    /// The doubly occupied orbitals, before the active ones on each side.
    pub n_core: usize,
    /// The α strings, over the active orbitals.
    pub alpha: &'a StringSet,
    /// The β strings, over the same orbitals.
    pub beta: &'a StringSet,
}

impl Space<'_> {
    /// The core and active orbitals.
    pub(crate) fn occupied(&self) -> usize {
        self.n_core + self.alpha.n_orbitals()
    }

    /// The determinants, a CI vector's length in the full layout.
    fn dimension(&self) -> usize {
        self.alpha.count() * self.beta.count()
    }

    /// Whether β's string overlaps are α's, and are not formed again.
    fn one_spin(&self) -> bool {
        self.alpha.strings() == self.beta.strings()
    }

    /// The lengths of the α strings' overlaps and of β's own.
    fn string_overlaps(&self) -> [usize; 2] {
        let own = |set: &StringSet| set.count().pow(2);
        [
            own(self.alpha),
            if self.one_spin() { 0 } else { own(self.beta) },
        ]
    }
}

/// One solution's orbitals and roots, over its own basis.
#[derive(Clone, Copy)]
pub struct Solution<'a> {
    /// The basis, placed at the solution's geometry.
    pub basis: &'a BasisSet,
    /// The core orbitals, then the active ones: `n_ao × (n_core + n_act)`.
    pub c: Part<'a, f64>,
    /// The CI vectors in the full layout, one root after another.
    pub roots: Part<'a, f64>,
}

/// The tenants of the caller's scratch
/// [`DeterminantTenants::determinant_overlaps`] runs in: the one layout
/// `mem_budget` declares and the body carves.
pub struct DeterminantSpans {
    dimension: usize,
    roots: [usize; 2],
    strings: Span<f64>,
    half: Span<f64>,
    kets: Span<f64>,
    results: Span<f64>,
    h_strings: Span<f64>,
    h_results: Span<f64>,
}

impl DeterminantSpans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// `roots`, the bra's count and the ket's, over `space`. On gpu0: the
    /// string overlaps (`m²` a spin, once where the two spins' strings are
    /// one set), two blocks the size of the ket's vectors and S; pinned, the
    /// host ends of the string overlaps and of S.
    #[must_use]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        space: &Space<'_>,
        roots: [usize; 2],
    ) -> Self {
        let dimension = space.dimension();
        let strings = space.string_overlaps().iter().sum();
        let kets = dimension * roots[1];
        let results = roots[0] * roots[1];
        Self {
            dimension,
            roots,
            strings: device.span(strings),
            half: device.span(kets),
            kets: device.span(kets),
            results: device.span(results),
            h_strings: pinned.span(strings),
            h_results: pinned.span(results),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the call.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> DeterminantTenants<'a> {
        DeterminantTenants {
            dimension: self.dimension,
            roots: self.roots,
            strings: scratch.device(GPU0, self.strings),
            half: scratch.device(GPU0, self.half),
            kets: scratch.device(GPU0, self.kets),
            results: scratch.device(GPU0, self.results),
            h_strings: scratch.pinned(GPU0, self.h_strings),
            h_results: scratch.pinned(GPU0, self.h_results),
        }
    }
}

/// [`DeterminantSpans`] carved for one call.
pub struct DeterminantTenants<'a> {
    dimension: usize,
    roots: [usize; 2],
    strings: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    kets: DeviceScratch<'a, f64>,
    results: DeviceScratch<'a, f64>,
    h_strings: PinnedScratch<'a, f64>,
    h_results: PinnedScratch<'a, f64>,
}

impl DeterminantTenants<'_> {
    /// S_IJ into `out`, at `I + n_bra J`, from the overlap `s_mo` of the
    /// two sides' core and active orbitals, `⟨φ_p(bra)|φ_q(ket)⟩` at
    /// `p + (n_core + n_act) q`, and `roots`, the bra's CI vectors and the
    /// ket's, each root after another in the full layout.
    ///
    /// # Errors
    /// `Unsupported` where the two cores overlap with `|det S_cc|` under
    /// 1e-6 or a NaN: the core orbitals are not carried into each other.
    /// Otherwise the failure of an enqueue, a gemm or the read.
    #[debug_requires(
        eq!(self.dimension, space.dimension()),
        "the space is the one the spans were laid out over"
    )]
    #[debug_requires(
        eq!(s_mo.len(), space.occupied().pow(2)),
        "s_mo is square over the core and active orbitals"
    )]
    #[debug_requires(
        eq!(roots[0].len(), self.dimension * self.roots[0])
            && eq!(roots[1].len(), self.dimension * self.roots[1]),
        "the vectors are the two sides' roots over the space"
    )]
    #[debug_requires(
        eq!(out.len(), self.roots[0] * self.roots[1]),
        "out is a number a pair of roots"
    )]
    pub fn determinant_overlaps(
        mut self,
        gpu: &GpuResources,
        space: &Space<'_>,
        s_mo: &[f64],
        roots: [Part<'_, f64>; 2],
        out: &mut [f64],
    ) -> Status {
        let (core, active) = eliminate_core(s_mo, space.n_core, space.alpha.n_orbitals())?;
        let [of_alpha, of_beta] = space.string_overlaps();
        let (alpha, beta) = self.h_strings.split_at_mut(of_alpha);
        string_overlaps(space.alpha, &active, alpha);
        if of_beta > 0 {
            string_overlaps(space.beta, &active, beta);
        }
        let stream = gpu.stream();
        // Not waited for: the host end is the lease's, and stays so until
        // the read below, which follows the copy on the stream.
        drop(stream.upload(&mut self.strings, self.h_strings)?);

        // A ket's vector column-major is C_Jᵀ, β by α, so B C_Jᵀ Aᵀ is
        // (A C_J Bᵀ)ᵀ, and S_IJ its dot product with the bra's column.
        let (m_alpha, m_beta) = (space.alpha.count(), space.beta.count());
        let (na, nb) = (as_i32(m_alpha)?, as_i32(m_beta)?);
        let [n_bra, n_ket] = self.roots;
        let a = part(&self.strings, 0, of_alpha);
        let b = match of_beta {
            0 => a,
            _ => part(&self.strings, of_alpha, of_beta),
        };
        let columns = as_i32(m_alpha * n_ket)?;
        gpu.gemm(
            OP_N,
            OP_N,
            nb,
            columns,
            nb,
            1.0,
            &b,
            nb,
            &roots[1],
            nb,
            0.0,
            &mut self.half,
            nb,
        )?;
        for ket in 0..n_ket {
            let from = part(&self.half, ket * self.dimension, self.dimension);
            let mut to = part_mut(&mut self.kets, ket * self.dimension, self.dimension);
            gpu.gemm(
                OP_N, OP_T, nb, na, na, 1.0, &from, nb, &a, na, 0.0, &mut to, nb,
            )?;
        }
        let (rows, d) = (as_i32(n_bra)?, as_i32(self.dimension)?);
        gpu.gemm(
            OP_T,
            OP_N,
            rows,
            as_i32(n_ket)?,
            d,
            1.0,
            &roots[0],
            d,
            &self.kets,
            d,
            0.0,
            &mut self.results,
            rows,
        )?;
        let host = turn_read!(stream.download(self.h_results, &self.results)?)?;
        // The core's determinant once a spin.
        for (s, x) in out.iter_mut().zip(host.iter()) {
            *s = core * core * x;
        }
        Ok(())
    }
}

/// The tenants of the caller's scratch [`Tenants::state_overlaps`] runs
/// in: the one layout `mem_budget` declares and the body carves.
pub struct Spans {
    n_ao: [usize; 2],
    s_ao: Span<f64>,
    half: Span<f64>,
    s_mo: Span<f64>,
    h_ao: Span<f64>,
    h_mo: Span<f64>,
    determinants: DeterminantSpans,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for the
    /// bra's and the ket's `n_ao` AOs and `roots` roots over `space`. On
    /// gpu0: the AOs' overlap, it half transformed and the orbitals'
    /// overlap; pinned, the host ends of the two overlaps; then
    /// [`DeterminantSpans::new`]'s.
    #[must_use]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        space: &Space<'_>,
        n_ao: [usize; 2],
        roots: [usize; 2],
    ) -> Self {
        let m = space.occupied();
        Self {
            n_ao,
            s_ao: device.span(n_ao[0] * n_ao[1]),
            half: device.span(n_ao[0] * m),
            s_mo: device.span(m * m),
            h_ao: pinned.span(n_ao[0] * n_ao[1]),
            h_mo: pinned.span(m * m),
            determinants: DeterminantSpans::new(device, pinned, space, roots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the call.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            n_ao: self.n_ao,
            s_ao: scratch.device(GPU0, self.s_ao),
            half: scratch.device(GPU0, self.half),
            s_mo: scratch.device(GPU0, self.s_mo),
            h_ao: scratch.pinned(GPU0, self.h_ao),
            h_mo: scratch.pinned(GPU0, self.h_mo),
            determinants: self.determinants.carve(scratch),
        }
    }
}

/// [`Spans`] carved for one call.
pub struct Tenants<'a> {
    n_ao: [usize; 2],
    s_ao: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    s_mo: DeviceScratch<'a, f64>,
    h_ao: PinnedScratch<'a, f64>,
    h_mo: PinnedScratch<'a, f64>,
    determinants: DeterminantTenants<'a>,
}

impl Tenants<'_> {
    /// S_IJ = ⟨I(bra)|J(ket)⟩ into `out`, at `I + n_bra J`: the bases may
    /// differ in geometry, in functions or in both.
    ///
    /// # Errors
    /// [`DeterminantTenants::determinant_overlaps`]'s, or the failure of an
    /// enqueue, a gemm or the read of the orbitals' overlap.
    #[debug_requires(
        eq!(self.n_ao[0], bra.basis.nao_sphe() as usize)
            && eq!(self.n_ao[1], ket.basis.nao_sphe() as usize),
        "the bases are the ones the spans were laid out over"
    )]
    #[debug_requires(
        eq!(bra.c.len(), self.n_ao[0] * space.occupied())
            && eq!(ket.c.len(), self.n_ao[1] * space.occupied()),
        "each side's C is its core and active orbitals"
    )]
    pub fn state_overlaps(
        mut self,
        gpu: &GpuResources,
        space: &Space<'_>,
        bra: &Solution<'_>,
        ket: &Solution<'_>,
        out: &mut [f64],
    ) -> Status {
        let stream = gpu.stream();
        overlap_mixed_into(bra.basis, ket.basis, &mut self.h_ao);
        // Not waited for, as the string overlaps' copy is not.
        drop(stream.upload(&mut self.s_ao, self.h_ao)?);
        let [n_bra, n_ket] = [as_i32(self.n_ao[0])?, as_i32(self.n_ao[1])?];
        let m = as_i32(space.occupied())?;
        let half = &mut self.half;
        gpu.gemm(
            OP_N, OP_N, n_bra, m, n_ket, 1.0, &self.s_ao, n_bra, &ket.c, n_ket, 0.0, half, n_bra,
        )?;
        let s_mo = &mut self.s_mo;
        gpu.gemm(
            OP_T, OP_N, m, m, n_bra, 1.0, &bra.c, n_bra, half, n_bra, 0.0, s_mo, m,
        )?;
        // The string determinants are taken of it on the host.
        let s_mo = turn_read!(stream.download(self.h_mo, &self.s_mo)?)?;
        self.determinants
            .determinant_overlaps(gpu, space, &s_mo, [bra.roots, ket.roots], out)
    }
}

/// Returns `det S_cc` and the active block with the core eliminated,
/// `S_aa − S_ac S_cc⁻¹ S_ca`, `n_act` square, of the orbitals' overlap
/// `s_mo`, column-major with the core first.
///
/// # Errors
/// `Unsupported` where `|det S_cc|` is under [`CORE_FLOOR`] or a NaN.
fn eliminate_core(s_mo: &[f64], n_core: usize, n_act: usize) -> Result<(f64, Vec<f64>)> {
    let m = n_core + n_act;
    let block = |row: usize, column: usize, rows: usize, columns: usize| -> Vec<f64> {
        (0..columns)
            .flat_map(|q| &s_mo[row + m * (column + q)..][..rows])
            .copied()
            .collect()
    };
    let core = block(0, 0, n_core, n_core);
    let det = determinant(&mut core.clone(), n_core);
    let refused = || {
        Error::unsupported(format!(
            "the two solutions' cores overlap with determinant {det:.3e}, under {CORE_FLOOR:.0e} \
             in magnitude: the core orbitals are not carried into each other"
        ))
    };
    if det.is_nan() || det.abs() < CORE_FLOOR {
        return Err(refused());
    }
    let carried = solve(&core, &block(0, n_core, n_core, n_act), n_core, n_act);
    let carried = carried.ok_or_else(refused)?;
    let mut active = block(n_core, n_core, n_act, n_act);
    for (tu, s) in active.iter_mut().enumerate() {
        let (t, u) = (tu % n_act, tu / n_act);
        let through: f64 = (0..n_core)
            .map(|i| s_mo[n_core + t + m * i] * carried[i + n_core * u])
            .sum();
        *s -= through;
    }
    Ok((det, active))
}

/// Writes `⟨a|a′⟩` of every two strings of `set` into `out`, at `a + m a′`:
/// the determinant of `active`'s rows a's orbitals and columns a′'s.
///
/// Both strings order their creators by ascending orbital, so there is no
/// further sign.
fn string_overlaps(set: &StringSet, active: &[f64], out: &mut [f64]) {
    let (n_act, n_e, m) = (set.n_orbitals(), set.n_electrons(), set.count());
    let orbitals: Vec<usize> = (set.strings().iter())
        .flat_map(|string| (0..n_act).filter(move |o| string >> o & 1 == 1))
        .collect();
    let of = |string: usize| &orbitals[n_e * string..][..n_e];
    let mut block: Vec<f64> = std::iter::repeat_n(0.0, n_e * n_e).collect();
    for (at, s) in out.iter_mut().enumerate() {
        let (bra, ket) = (of(at % m), of(at / m));
        let pairs = ket.iter().flat_map(|u| bra.iter().map(move |t| (t, u)));
        for (x, (t, u)) in block.iter_mut().zip(pairs) {
            *x = active[t + n_act * u];
        }
        *s = determinant(&mut block, n_e);
    }
}

/// The determinant of the `n × n` column-major `a`, overwritten, by
/// elimination with partial pivoting; 1 at n = 0.
fn determinant(a: &mut [f64], n: usize) -> f64 {
    let mut det = 1.0;
    for k in 0..n {
        let pivot = (k..n).fold(k, |p, i| {
            if a[i + n * k].abs() > a[p + n * k].abs() {
                i
            } else {
                p
            }
        });
        let d = a[pivot + n * k];
        if d == 0.0 {
            return 0.0;
        }
        if pivot != k {
            for j in k..n {
                a.swap(k + n * j, pivot + n * j);
            }
            det = -det;
        }
        det *= d;
        for i in k + 1..n {
            let f = a[i + n * k] / d;
            for j in k + 1..n {
                a[i + n * j] -= f * a[k + n * j];
            }
        }
    }
    det
}
