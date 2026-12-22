//! The orbital fourth derivative of the energy polynomial, ℰ⁽⁴⁾\[I; a₁, a₂,
//! a₃, a₄\]: the energy at the integrals I∘X (every index transformed by
//! X, `h → Xᵀ h X`) differentiated at X = 1 along four general matrices,
//! each on a different index, summed over every ordered choice of
//! positions. The one-electron part has two indices and drops out, so it
//! is the two-electron part alone,
//!
//! ```text
//! ℰ⁽⁴⁾[I; a₁, a₂, a₃, a₄] = ½ Σ_σ Σ_pqkl (pq|kl)[a_σ1, a_σ2, a_σ3, a_σ4] Γ_pqkl
//!                         = 4 Σ_{ij|kl} Σ_Q ⟨M_ij,Q, Γ M_kl,Q⟩,    M_ij,Q = a_iᵀ L_Q a_j
//! ```
//!
//! σ over the 24 orderings and {ij|kl} over the three splits of the four
//! into two pairs, the 8 orderings of a split equal under Γ's 8-fold
//! symmetry. Γ is the 2-RDM of every MO at the functional
//! `E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ)` of [`crate::gradient`], the core,
//! core–active and active blocks over the occupied orbitals
//! ([`crate::exy`]'s `occupied_rdms`), so the densities handed in may be
//! a root's (ω = 1), an average's, or a symmetric transition pair's
//! (ω its overlap): the CI jets of the parameter fourth derivative read
//! it at each. The matrices are general, K or τ, any block.
//!
//! **Over density fitting**, on gpu0: `L_Q = Cᵀ B_Q C`, `n_aux n_mo²`,
//! the manager's [`EriManager::transform`] of C by C once in
//! [`FourthDerivative::new`], as [`crate::third_derivative`] reads it.
//! Each [`FourthDerivative::value`] is, over the occupied columns, four
//! right transforms `L a_j` (one gemm each), the six `M_ij` (one
//! strided-batched gemm each), three `Y = M_kl Γ` and three dots, one
//! read. Its one manager call is [`EriManager::transform`] at `(n_mo,
//! n_mo)`, so the ERI buffer's question is [`EriManager::transform_least`]
//! and [`EriManager::transform_fits`] there, [`crate::exy`]'s.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 L, the four `L a_j`, two pair tensors, a
//! `Y`, the occupied Γ and the scalar; pinned, the transform's slab and
//! the densities' host end.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::exy::occupied_rdms;
use crate::{OP_N, OP_T, home};

/// The GPU everything past the manager's transform runs on.
const GPU0: usize = 0;

/// The three splits of the four matrices into two pairs, `(i, j | k, l)`.
const SPLITS: [[usize; 4]; 3] = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]];

/// What the tenants are laid out for: `n_ao`, `n_mo`, the core and active
/// orbitals and `n_aux`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
}

impl Shape {
    fn o(&self) -> usize {
        self.nc + self.a
    }
}

/// The fourth derivative's tenants of the caller's step scratch (the
/// module's "Its scratch"): the next tenants of the caller's layouts.
pub struct Spans {
    shape: Shape,
    l: Span<f64>,
    right: [Span<f64>; 4],
    pairs: [Span<f64>; 2],
    y: Span<f64>,
    gamma: Span<f64>,
    out: Span<f64>,
    h_io: Span<f64>,
    h_raw: Span<f64>,
}

impl Spans {
    /// The tenants at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, the next tenants of `device` and `pinned`, the step's gpu0
    /// layouts. On the device L, `n_aux n_mo²`; four `n_aux n_mo n_occ`;
    /// three `n_aux n_occ²`; Γ, `n_occ⁴`. Pinned: the transform's slab,
    /// `n_aux n_mo²`, and `n_occ⁴` more.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "an active orbital, the spaces within n_mo, at most n_ao"
    )]
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
    ) -> Spans {
        let shape = Shape {
            n: dims.n_ao,
            m: n_mo,
            nc: n_core,
            a: n_act,
            q: dims.n_aux,
        };
        let (m, o, q) = (n_mo, shape.o(), shape.q);
        Spans {
            shape,
            l: device.span(q * m * m),
            right: [(); 4].map(|()| device.span(q * m * o)),
            pairs: [(); 2].map(|()| device.span(q * o * o)),
            y: device.span(q * o * o),
            gamma: device.span(o.pow(4)),
            out: device.span(1),
            h_io: pinned.span((q * m * m).max(o * o + o.pow(4))),
            h_raw: pinned.span(o.pow(4)),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`FourthDerivative::new`] runs in them as often as it is called.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            l: scratch.device(GPU0, self.l),
            right: self.right.map(|span| scratch.device(GPU0, span)),
            pairs: self.pairs.map(|span| scratch.device(GPU0, span)),
            y: scratch.device(GPU0, self.y),
            gamma: scratch.device(GPU0, self.gamma),
            out: scratch.device(GPU0, self.out),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_raw: scratch.pinned(GPU0, self.h_raw),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    l: DeviceScratch<'a, f64>,
    right: [DeviceScratch<'a, f64>; 4],
    pairs: [DeviceScratch<'a, f64>; 2],
    y: DeviceScratch<'a, f64>,
    gamma: DeviceScratch<'a, f64>,
    out: DeviceScratch<'a, f64>,
    /// The end every copy takes and gives back.
    h_io: Option<PinnedScratch<'a, f64>>,
    h_raw: PinnedScratch<'a, f64>,
}

/// ℰ⁽⁴⁾ at one set of orbitals, in its tenants: [`FourthDerivative::value`]
/// at any densities and matrices.
pub struct FourthDerivative<'a, 't> {
    t: &'a mut Tenants<'t>,
}

impl<'a, 't> FourthDerivative<'a, 't> {
    /// The derivative at the orbitals `c`, `n_ao × n_mo` on gpu0 (the
    /// core, the active, then the virtual columns): L by the manager's
    /// [`EriManager::transform`] of C by C, over every GPU with the GPU
    /// guards and the manager's in `held` (the manager made at a least
    /// holding [`EriManager::transform_least`]'s at `(n_mo, n_mo)`);
    /// `basis` is the orbital set it was built for. `t` is
    /// [`Spans::carve`]'s, laid out for these orbitals, borrowed.
    ///
    /// # Errors
    /// The transform's, an enqueue's or a copy's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the host end of the tenants with it.
    #[debug_requires(
        eq!(t.shape.n, dims.n_ao) && eq!(t.shape.q, dims.n_aux),
        "the tenants were laid out for this manager"
    )]
    #[debug_requires(eq!(c.len(), dims.n_ao * t.shape.m), "C is n_ao × n_mo")]
    #[debug_requires(
        fits_i32!((dims.n_aux * t.shape.m).checked_mul(t.shape.m))
            && fits_i32!((t.shape.o() * t.shape.o()).checked_mul(t.shape.o() * t.shape.o())),
        "n_aux n_mo² and n_occ⁴ are 32-bit extents"
    )]
    #[track_caller]
    pub fn new(
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        c: Part<'_, f64>,
        t: &'a mut Tenants<'t>,
    ) -> Result<Self> {
        let (m, q) = (t.shape.m, t.shape.q);
        let mut io = home(&mut t.h_io, "fourth derivative's");
        manager.transform(dims, basis, held, (c, m), (c, m), &mut io[..q * m * m])?;
        io = turn_read!(held.gpu(GPU0).stream().upload(&mut t.l, io)?)?;
        t.h_io = Some(io);
        Ok(FourthDerivative { t })
    }

    /// ℰ⁽⁴⁾\[I; a₁, a₂, a₃, a₄\] at the densities `(gamma, gamma2, omega)`
    /// and the four `n_mo × n_mo` column-major matrices `a` on gpu0, on
    /// gpu0's stream with its read. γ is `n_act²`, `γ_tu` at `t + n_act u`,
    /// Γ `n_act⁴`, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`, as
    /// [`crate::fock::build`] takes them, and ω the core's weight.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        eq!(gamma.len(), self.t.shape.a.pow(2)) && eq!(gamma2.len(), self.t.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(a[0].len(), self.t.shape.m.pow(2))
            && eq!(a[1].len(), self.t.shape.m.pow(2))
            && eq!(a[2].len(), self.t.shape.m.pow(2))
            && eq!(a[3].len(), self.t.shape.m.pow(2)),
        "each matrix is n_mo × n_mo"
    )]
    pub fn value(
        &mut self,
        held: &mut Held<'_>,
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        a: [&Part<'_, f64>; 4],
    ) -> Result<f64> {
        let s = self.t.shape;
        let (m, q, o) = (s.m, s.q, s.o());
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            l,
            right,
            pairs: [m_ij, m_kl],
            y,
            gamma: gamma_occ,
            out,
            h_io,
            h_raw,
            ..
        } = &mut *self.t;
        let mut io = home(h_io, "fourth derivative's");

        // Γ over the occupied orbitals, 8-fold symmetrized, up.
        {
            let (d_host, rest) = io.split_at_mut(o * o);
            occupied_rdms(
                (s.nc, s.a),
                (gamma, gamma2, omega),
                (d_host, &mut rest[..o.pow(4)], h_raw),
            );
        }
        io.copy_within(o * o..o * o + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(gamma_occ, io)?)?;

        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi) = (m as i32, o as i32, q as i32);
        let qooi = qi * oi * oi;
        // L a_j over a_j's occupied columns, `(Q, p, j)` at
        // `Q + n_aux (p + n_mo j)`.
        for (aj, rj) in a.iter().zip(right.iter_mut()) {
            gpu.gemm(
                OP_N,
                OP_N,
                qi * mi,
                oi,
                mi,
                1.0,
                &*l,
                qi * mi,
                *aj,
                mi,
                0.0,
                rj,
                qi * mi,
            )?;
        }
        // M_ij = a_iᵀ (L a_j) over the occupied pair, `(Q, p, q)` at
        // `Q + n_aux (p + n_occ q)`: one occupied q a batch.
        let pair =
            |ai: &Part<'_, f64>, rj: &DeviceScratch<'_, f64>, into: &mut DeviceScratch<'_, f64>| {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    qi,
                    oi,
                    mi,
                    1.0,
                    rj,
                    qi,
                    i64::from(qi * mi),
                    ai,
                    mi,
                    0,
                    0.0,
                    into,
                    qi,
                    i64::from(qi * oi),
                    oi,
                )
            };
        let ooi = oi * oi;
        for (split, [i, j, k, ll]) in SPLITS.into_iter().enumerate() {
            pair(a[i], &right[j], m_ij)?;
            pair(a[k], &right[ll], m_kl)?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                ooi,
                ooi,
                1.0,
                &*m_kl,
                qi,
                &*gamma_occ,
                ooi,
                0.0,
                y,
                qi,
            )?;
            let beta = if split == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_T, OP_N, 1, 1, qooi, 1.0, &*m_ij, qooi, &*y, qooi, beta, out, 1,
            )?;
        }
        io = turn_read!(gpu.stream().download(io, &*out)?)?;
        let value = 4.0 * io[0];
        *h_io = Some(io);
        Ok(value)
    }
}
