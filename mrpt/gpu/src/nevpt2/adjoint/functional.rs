//! Holds the functional's shape, [`Functional`], and the lengths of the
//! arrays and the scratch its builders, their adjoint and the source term
//! take.
//!
//! # The functional
//!
//! ```text
//! F^I_pq = h_pq + Σ_j [2 (pq|jj) − (pj|jq)]
//! ε_p    = F^I_pp + Σ_tu γ_tu [(pp|tu) − ½ (pt|up)]          p core or virtual
//! h1e = F^I_tu,  h1e_v_si = F^I_ti,  h1e_v_sir = F^I_ai,  h1e_v_sr = F^I_at − Σ_u (au|ut)
//! ```
//!
//! with `(pq|rs) = Σ_L B_L,pq B_L,rs`, j over the whole core. Three choices
//! fix what the functional is:
//!
//! - **The orbitals are taken as they are**: ε is the generalized Fock's
//!   diagonal at the orbitals given, never re-canonicalized.
//! - **ε moves with γ**: it is built from `(h, B, γ)` at every call, never
//!   an input.
//! - **dm1 and dm2 are traces of dm3**, `dm2[p,q,r,s] = Σ_t dm3[p,q,r,s,t,t]
//!   / N` and dm1 the same of dm2 (`nevpt2.tex` eq. `traces`): on an
//!   N-electron vector they are `make_dm123`'s `⟨E_pq E_rs⟩` and γ to
//!   rounding, and no RDM but dm3 depends on c directly.
//!
//! Beyond the energy's five blocks the builders read **B_cc whole** and
//! **B_vv's diagonal**, `B_L,aa`; nothing reads B_vv off it.
//!
//! # The frozen core
//!
//! **The split is by reader** (`docs/nevpt2_gradient.md`, "Frozen core"):
//! the builders run over the whole core, the frozen orbitals the first
//! [`Functional::frozen`], so h1e, every `h1e_v_*` value and ε are the
//! all-electron ones; the class walk reads the correlated frame. Its
//! blocks are B_ca's and B_cv's rows past the frozen core and B_vc over
//! the correlated core, and `h1e_v_si`, `h1e_v_sir` and e_core the
//! correlated core's columns and elements of the whole core's, each a
//! permute. [`Functional::counts`] is the frame's, its core the correlated
//! one, as [`class_energies`] takes it.
//!
//! [`class_energies`]: crate::nevpt2::sc::class_energies

use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_core::error_handling::Result;

use super::layout::{Dims, Holds, Shape};
use super::runs::{core_run, run_need, terms};
use super::table::BUILDS;
use super::tile::{capped, rows};
use crate::class::Batch;
use crate::integrals::{Counts, h2e_scratch};
use crate::intermediates::adjoint::{einsum_adjoint_scratch, term_adjoint_scratch};
use crate::intermediates::{einsum_scratch, quadratic_scratch};
use crate::nevpt2::sc::class_energies_scratch;

/// The functional's shape: the class walk's counts, the frozen core in
/// front of them, and the active electrons.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(f.n_mo(), 12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Functional {
    /// The class walk's frame: the correlated core, the active and the
    /// virtual orbitals, and the aux functions.
    pub counts: Counts,
    /// The frozen core orbitals, the lowest, before the correlated core.
    pub frozen: usize,
    /// The active electrons N, `N_α + N_β`: the traces' divisor.
    pub electrons: usize,
    /// The tile cap in bytes ([`TILE_BYTES`] by default, `[nevpt2]
    /// tile_mib` set): every scratch the functional's tables declare and
    /// every build over that scratch tiles under it, so the plan and the
    /// build read one value.
    ///
    /// [`TILE_BYTES`]: super::TILE_BYTES
    pub tile_bytes: usize,
}

impl Functional {
    /// Every orbital, `n_f + n_core + n_act + n_virt`.
    #[must_use]
    pub fn n_mo(&self) -> usize {
        let c = &self.counts;
        self.frozen + c.core + c.act + c.virt
    }

    /// The doubles of `arrays` [`builders`] writes: every array of the
    /// module's "The builders", each dense, one after another.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
    /// let f = |frozen| Functional { counts, frozen, electrons: 4, tile_bytes: TILE_BYTES };
    /// assert!(f(1).arrays_len() > f(0).arrays_len());
    /// ```
    ///
    /// [`builders`]: super::builders
    #[must_use]
    pub fn arrays_len(&self) -> usize {
        Shape::of(self).lens().iter().sum()
    }

    /// The `(device, pinned)` doubles of scratch [`builders`] takes over a
    /// CI vector of `n_det` determinants: the most of its einsums', h2e's
    /// and `rdm3`'s unfolded, as its callers declare no parity, at a tile of
    /// every determinant capped at `tile_bytes` but never under one
    /// determinant's; and the host end's, the δs going up and ε coming
    /// down. [`Self::streamed_scratch`] plans the parity its caller declares.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// use fb_ci::rdm::{Parity, rdm3_scratch_len};
    ///
    /// // CAS(12,12), 924² determinants: the tile is capped, not every
    /// // determinant's 164 KiB; past one determinant's, only the tile and
    /// // `rdm3`'s Φ and Φ̃ over every determinant.
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 12, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 12,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (whole, one) = (f.builders_scratch(924 * 924).unwrap(), f.builders_scratch(1).unwrap());
    /// let phi = rdm3_scratch_len(12, 924 * 924, 0, Parity::None)
    ///     - rdm3_scratch_len(12, 1, 0, Parity::None);
    /// assert!(whole.0 - one.0 <= (1 << 28) / 8 + phi);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum the lowering refuses at these counts.
    ///
    /// [`builders`]: super::builders
    pub fn builders_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let rdm3 = capped(s.tile, n_det, |w| {
            rdm3_scratch_len(s.a, n_det, w, Parity::None)
        });
        let mut device = h2e_scratch(s.a).max(rdm3);
        for build in BUILDS {
            for term in build.terms {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                let need = match term.batched {
                    true => quadratic_scratch(term.spec, &dims)?,
                    false => einsum_scratch(term.spec, &dims, s.dims(build.out).s())?,
                };
                device = device.max(need);
            }
        }
        Ok((device, s.pinned()))
    }

    /// The `(device, pinned)` doubles of scratch [`sc_energy`] takes: the
    /// more of [`Self::builders_scratch`]'s and of [`class_energies_scratch`]'s
    /// at `batch`, which reuse one scratch in turn.
    ///
    /// # Errors
    /// Either's.
    ///
    /// [`sc_energy`]: super::sc_energy
    pub fn sc_energy_scratch(&self, n_det: usize, batch: Batch) -> Result<(usize, usize)> {
        let (bd, bp) = self.builders_scratch(n_det)?;
        let (cd, cp) = class_energies_scratch(&self.counts, batch)?;
        Ok((bd.max(cd), bp.max(cp)))
    }

    /// The `(device, pinned)` doubles of scratch [`sc_adjoint`] takes over
    /// a CI vector of `n_det` determinants beside its walk's, which reuses
    /// the one scratch in turn: the most of [`Self::builders_scratch`]'s,
    /// each term's adjoint's, `rdm3_adjoint`'s unfolded, as its callers
    /// declare no parity, at a tile of every determinant capped as the
    /// forward's, h2e's adjoint's, and Λ's copy
    /// for its symmetrization, `n_mo²` an aux row, a batch of rows capped
    /// as the tile; and the host end's, the forward's, which holds ε's bars
    /// going up.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, _) = f.adjoint_scratch(36).unwrap();
    /// assert!(device >= f.builders_scratch(36).unwrap().0);
    /// assert!(device >= 10 * f.n_mo() * f.n_mo());
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses at
    /// these counts.
    ///
    /// [`sc_adjoint`]: super::sc_adjoint
    pub fn adjoint_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let (forward, pinned) = self.builders_scratch(n_det)?;
        let m = s.m();
        let mut device = forward
            .max(capped(s.tile, n_det, |w| {
                rdm3_adjoint_scratch_len(s.a, n_det, w, Parity::None, true)
            }))
            .max(h2e_scratch(s.a))
            .max(rows(s.tile, m * m, s.q) * m * m)
            .max(m * m);
        for build in BUILDS {
            for term in build.terms {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                for k in 0..dims.len() {
                    let need = match term.batched {
                        true => term_adjoint_scratch(term.spec, &dims)?,
                        false => {
                            einsum_adjoint_scratch(term.spec, &dims, k, s.dims(build.out).s())?
                        }
                    };
                    device = device.max(need);
                }
            }
        }
        Ok((device, pinned))
    }

    /// The `(device, pinned)` doubles of scratch [`orbital_source`] takes
    /// over `n_ao` AO functions: D on gpu0, `n_ao n_mo`; and its host end,
    /// a batch of Λ's orbital columns on its way down, `n_aux n_mo` a
    /// column, capped as the tile, beside D on its way up, `n_ao n_mo`.
    /// The manager's pass takes its own, made at
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))`.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// assert_eq!(f.source_scratch(14), (14 * 12, 10 * 12 * 12 + 14 * 12));
    /// ```
    ///
    /// [`orbital_source`]: super::orbital_source
    #[must_use]
    pub fn source_scratch(&self, n_ao: usize) -> (usize, usize) {
        let (m, q) = (self.n_mo(), self.counts.aux);
        (n_ao * m, rows(self.tile_bytes, q * m, m) * q * m + n_ao * m)
    }

    /// The doubles of the batch of B's orbital rows [`builders`] takes up
    /// from B's host end into the front of its scratch, through its host
    /// end: the widest under the tile's cap, never under one row.
    ///
    /// [`builders`]: super::builders
    pub(in crate::nevpt2) fn b_rows(&self) -> usize {
        let (m, q) = (self.n_mo(), self.counts.aux);
        rows(self.tile_bytes, m * q, m) * m * q
    }

    /// The doubles of [`builders_streamed`]' arrays and of
    /// [`sc_adjoint_streamed`]'s bars, one layout: [`Self::arrays_len`]'s
    /// without B_cv, B_vc and B_cc, the core's δ a vector of ones. The
    /// walk's bars on B_cv and B_vc are the stage's ([`StreamedBars`]),
    /// none on gpu0 beside these.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let (q, c, v) = (10, 2, 5);
    /// let counts = Counts { aux: q, core: c, act: 4, virt: v };
    /// let f = Functional { counts, frozen: 1, electrons: 4, tile_bytes: TILE_BYTES };
    /// let (arrays, bars) = f.streamed_lens();
    /// let cw = c + 1;
    /// let cubic = q * (cw * v + v * c + cw * cw) + cw * cw - cw;
    /// assert_eq!(arrays, f.arrays_len() - cubic);
    /// assert_eq!(bars, arrays);
    /// ```
    ///
    /// [`builders_streamed`]: super::builders_streamed
    /// [`sc_adjoint_streamed`]: super::sc_adjoint_streamed
    /// [`StreamedBars`]: crate::integrals::StreamedBars
    #[must_use]
    pub fn streamed_lens(&self) -> (usize, usize) {
        let len = Shape::of(self).holding(Holds::Streamed).lens().iter().sum();
        (len, len)
    }

    /// The `(device, pinned)` doubles of scratch [`builders_streamed`]
    /// and [`sc_adjoint_streamed`] take over a CI vector of `n_det`
    /// determinants declared `parity` beside the walk's, which reuses the
    /// one scratch in turn: [`Self::adjoint_scratch`]'s over the streamed
    /// layout, `rdm3`'s and `rdm3_adjoint`'s at `parity` (folded over the
    /// spin-swap triangle where it is even or odd, unfolded at
    /// [`Parity::None`], the declaration of a caller that cannot say), but for
    /// Λ's copy, Λ being symmetrized on the host, and for a run of the
    /// whole core's rows (B's, B_cv's and B_cc's and their bars, the
    /// widest under the tile's cap, [`Functional::tile_bytes`], never under one
    /// row); and the host end's, the forward's beside the run's rows of
    /// B going up and a row of Λ coming down.
    ///
    /// ```
    /// use fb_ci::rdm::Parity;
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, pinned) = f.streamed_scratch(36, Parity::None).unwrap();
    /// let one = Functional { tile_bytes: 1, ..f };
    /// let (one_row, _) = one.streamed_scratch(36, Parity::None).unwrap();
    /// assert!(one_row < device);
    /// assert!(pinned >= 3 * 12 * 10);
    /// // Even roots fold Φ, Φ̃ and their bars over the triangle.
    /// assert!(f.streamed_scratch(36, Parity::Even).unwrap().0 <= device);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses
    /// at these counts.
    ///
    /// [`builders_streamed`]: super::builders_streamed
    /// [`sc_adjoint_streamed`]: super::sc_adjoint_streamed
    pub fn streamed_scratch(&self, n_det: usize, parity: Parity) -> Result<(usize, usize)> {
        let s = Shape::of(self).holding(Holds::Streamed);
        let (m, q) = (s.m(), s.q);
        let width = core_run(&s);
        let mut device = h2e_scratch(s.a)
            .max(capped(s.tile, n_det, |w| {
                rdm3_scratch_len(s.a, n_det, w, parity)
            }))
            .max(capped(s.tile, n_det, |w| {
                rdm3_adjoint_scratch_len(s.a, n_det, w, parity, true)
            }))
            .max(m * m)
            .max(m * q)
            .max(run_need(&s, width)?);
        for build in BUILDS {
            for term in terms(build, s.held) {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                let out = s.dims(build.out);
                let need = if term.batched {
                    quadratic_scratch(term.spec, &dims)?
                        .max(term_adjoint_scratch(term.spec, &dims)?)
                } else {
                    let mut need = einsum_scratch(term.spec, &dims, out.s())?;
                    for k in 0..dims.len() {
                        need = need.max(einsum_adjoint_scratch(term.spec, &dims, k, out.s())?);
                    }
                    need
                };
                device = device.max(need);
            }
        }
        let pinned = s.pinned().max(width * m * q).max(s.cw * q);
        Ok((device, pinned))
    }
}
