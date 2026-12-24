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
//!
//! **The parameters' fourth derivative** 𝒬(ζ, a, b, c) = ∇⁴_λ E_SA
//! (`docs/casscf_cubic.md`, "A state average's root") is
//! [`ParameterDerivative::value`]: eq. master at four indices, none on the
//! integrals, `E_SA(λ) = Σ_r w_r ℰ(I; e^K; c_r(λ), c_r(λ))` in
//! [`crate::third_derivative`]'s parameters, `c_r(λ) = e^A c_r`. With the
//! jets `X^S` of e^K and `c_r^B` of e^A over the subsets of the four
//! columns, each `(1/|S|) Σ_{i∈S} K_i X^(S∖i)`, X^∅ = 1 and c_r^∅ = c_r,
//!
//! ```text
//! 𝒬 = Σ_Q Σ_{π ∈ Part(Q̄)} ℰ^(|π|)[𝔡_Q; X^π₁, …, X^π_|π|],    𝔡_Q = Σ_r w_r Σ_{B ⊆ Q} T(c_r^B, c_r^(Q∖B))
//! ```
//!
//! Q the columns on the CI vectors and Q̄ the rest, on the orbitals:
//! sixteen densities, each the symmetric transition RDMs of its jets
//! ([`fb_ci::rdm::trans_rdm12`]) with ω their overlap, and the 52 set
//! partitions of their complements. A k-fold ℰ^(k) is ℰ⁽⁴⁾ with its
//! last 4 − k matrices the identity, over (4 − k)!, and its one-electron
//! part, nonzero to k = 2, `2 ⟨M₁ᵀ h M₂, D⟩` with the identity padding
//! likewise, over (2 − k)!. V_nn enters only the Q of all four, whose ω
//! is the fourth derivative of the roots' unit norm, zero: it is left out.
//! A column is [`crate::third_derivative`]'s, its CI rows in the energy's
//! convention and taken off every root, Θ at the caller's [`Rotations`].
//! Its scratch, [`ParameterSpans`], is ℰ⁽⁴⁾'s and, on gpu0, h, the
//! identity and fifteen jets `n_mo²` each, sixteen CI jets and the four
//! columns' d, `L R` each, the RDMs' and their scratch; pinned, a
//! density's sums.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::exy::occupied_rdms;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::Rotations;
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
        manager.transform(
            dims,
            basis,
            held,
            (c, m),
            (c, m),
            (None, &mut io[..q * m * m]),
        )?;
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

/// The four columns' subsets, as bit masks.
const SUBSETS: usize = 16;
/// The set partitions of four, Bell's B₄.
const MOST_PARTITIONS: usize = 15;

/// The set partitions of the bits of `p`, each its blocks' masks and their
/// count, into `into`; the number written.
fn partitions(p: usize, into: &mut [([usize; 4], usize); MOST_PARTITIONS]) -> usize {
    fn walk(
        rest: usize,
        (mut blocks, k): ([usize; 4], usize),
        into: &mut [([usize; 4], usize); MOST_PARTITIONS],
        n: &mut usize,
    ) {
        if rest == 0 {
            into[*n] = (blocks, k);
            *n += 1;
            return;
        }
        let low = rest.isolate_lowest_one();
        let others = rest ^ low;
        let mut with = others;
        loop {
            blocks[k] = low | with;
            walk(rest ^ blocks[k], (blocks, k + 1), into, n);
            if with == 0 {
                break;
            }
            with = (with - 1) & others;
        }
    }
    let mut n = 0;
    walk(p, ([0; 4], 0), into, &mut n);
    n
}

/// What [`ParameterSpans`] is laid out for, past ℰ⁽⁴⁾'s: a CI vector's
/// full length and the roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Roots {
    l: usize,
    r: usize,
}

/// 𝒬's tenants of the caller's step scratch (the module's "The
/// parameters' fourth derivative"): ℰ⁽⁴⁾'s, then the jets'.
pub struct ParameterSpans {
    fourth: Spans,
    roots: Roots,
    h_mo: Span<f64>,
    half: Span<f64>,
    x: [Span<f64>; SUBSETS],
    jets: [Span<f64>; SUBSETS],
    d: [Span<f64>; 4],
    theta: [Span<f64>; 4],
    ctv: Span<f64>,
    dtv: Span<f64>,
    g1: Span<f64>,
    g2: Span<f64>,
    work: Span<f64>,
    z1: Span<f64>,
    w1: Span<f64>,
    d_occ: Span<f64>,
    e1: Span<f64>,
    h_io: Span<f64>,
    h_acc: Span<f64>,
}

impl ParameterSpans {
    /// The tenants for `n_roots` roots over the strings `alpha` and `beta`
    /// at `(n_mo, n_core, n_act)` orbitals of the manager of `dims`, the
    /// next tenants of `device` and `pinned`, the step's gpu0 layouts.
    /// Past [`Spans::new`]'s, on the device with L a CI vector's full
    /// length and R the roots: sixteen `n_mo²` and one `n_ao n_mo`;
    /// twenty `L R`; the RDMs, `n_act⁴`, and their scratch; `n_mo n_occ`,
    /// two `n_occ²` and twelve `R²`. Pinned: `n_act² + n_act⁴` twice, and
    /// `n_mo²`.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao) && le!(1, n_roots),
        "an active orbital, the spaces within n_mo, at most n_ao, and a root"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
    ) -> ParameterSpans {
        let fourth = Spans::new((device, pinned), dims, (n_mo, n_core, n_act));
        let roots = Roots {
            l: alpha.strings().len() * beta.strings().len(),
            r: n_roots,
        };
        let (m, o, a, lr, rr) = (
            n_mo,
            n_core + n_act,
            n_act,
            roots.l * roots.r,
            n_roots * n_roots,
        );
        ParameterSpans {
            fourth,
            roots,
            h_mo: device.span(m * m),
            half: device.span(dims.n_ao * m),
            x: [(); SUBSETS].map(|()| device.span(m * m)),
            jets: [(); SUBSETS].map(|()| device.span(lr)),
            d: [(); 4].map(|()| device.span(lr)),
            theta: [(); 4].map(|()| device.span(rr)),
            ctv: device.span(rr),
            dtv: device.span(rr),
            g1: device.span(a * a),
            g2: device.span(a.pow(4)),
            work: device.span(rdm::scratch_len(a, roots.l)),
            z1: device.span(m * o),
            w1: device.span(o * o),
            d_occ: device.span(o * o),
            e1: device.span(1),
            h_io: pinned.span((m * m).max(a.pow(4)).max(2 * rr)),
            h_acc: pinned.span(a * a + a.pow(4)),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`ParameterDerivative::new`] runs in them as often as it is called.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> ParameterTenants<'a> {
        let on = |span: Span<f64>| scratch.device(GPU0, span);
        ParameterTenants {
            fourth: self.fourth.carve(scratch),
            roots: self.roots,
            h_mo: on(self.h_mo),
            half: on(self.half),
            x: self.x.map(on),
            jets: self.jets.map(on),
            d: self.d.map(on),
            theta: self.theta.map(on),
            ctv: on(self.ctv),
            dtv: on(self.dtv),
            g1: on(self.g1),
            g2: on(self.g2),
            work: on(self.work),
            z1: on(self.z1),
            w1: on(self.w1),
            d_occ: on(self.d_occ),
            e1: on(self.e1),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_acc: scratch.pinned(GPU0, self.h_acc),
        }
    }
}

/// [`ParameterSpans::new`]'s tenants carved for one body
/// ([`ParameterSpans::carve`]).
pub struct ParameterTenants<'a> {
    fourth: Tenants<'a>,
    roots: Roots,
    h_mo: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    /// `X^S` at S, X^∅ the identity.
    x: [DeviceScratch<'a, f64>; SUBSETS],
    /// `c^B` at B, every root side by side, c^∅ the roots.
    jets: [DeviceScratch<'a, f64>; SUBSETS],
    d: [DeviceScratch<'a, f64>; 4],
    theta: [DeviceScratch<'a, f64>; 4],
    ctv: DeviceScratch<'a, f64>,
    dtv: DeviceScratch<'a, f64>,
    g1: DeviceScratch<'a, f64>,
    g2: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    z1: DeviceScratch<'a, f64>,
    w1: DeviceScratch<'a, f64>,
    d_occ: DeviceScratch<'a, f64>,
    e1: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    /// A density's γ then Γ, summed over its jets.
    h_acc: PinnedScratch<'a, f64>,
}

/// 𝒬 at one point, in its tenants: [`ParameterDerivative::value`] at any
/// four columns.
pub struct ParameterDerivative<'a, 't> {
    t: &'a mut ParameterTenants<'t>,
    pairs: Pairs,
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    weights: &'a [f64],
    rotations: Rotations,
}

impl<'a, 't> ParameterDerivative<'a, 't> {
    /// 𝒬 at the orbitals `c` (`n_ao × n_mo` on gpu0: the core, the active,
    /// then the virtual columns), `h` the core Hamiltonian (`n_ao²` on
    /// gpu0), and the roots `roots` (unit, orthogonal, side by side in the
    /// full layout over `alpha` and `beta`, root r at `r L`) at `weights`,
    /// a column's Θ at `rotations`' pairs. L by the manager's
    /// [`EriManager::transform`] of C by C, as [`FourthDerivative::new`];
    /// then on gpu0 h in the MO basis and the identity. `t` is
    /// [`ParameterSpans::carve`]'s, laid out for these sets, orbitals and
    /// roots, borrowed.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, the transform's, an enqueue's or a copy's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the host end of the tenants with it.
    #[debug_requires(
        eq!(t.fourth.shape.n, dims.n_ao) && eq!(t.fourth.shape.q, dims.n_aux)
            && eq!(t.roots.r, weights.len()),
        "the tenants were laid out for this manager and these roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * t.fourth.shape.m) && eq!(h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(roots.len(), t.roots.l * t.roots.r)
            && eq!(alpha.strings().len() * beta.strings().len(), t.roots.l),
        "the roots are R vectors in the full layout over these sets"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * t.fourth.shape.m).checked_mul(t.fourth.shape.m))
            && fits_i32!(t.roots.l.checked_mul(t.roots.r))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², L R and n_ao² are 32-bit extents"
    )]
    #[track_caller]
    pub fn new(
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (alpha, beta): (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
        (roots, weights, rotations): (Part<'_, f64>, &'a [f64], Rotations),
        t: &'a mut ParameterTenants<'t>,
    ) -> Result<Self> {
        let s = t.fourth.shape;
        let pairs = Pairs::new(s.m, s.nc, s.a)?;
        FourthDerivative::new(manager, (dims, basis), held, c, &mut t.fourth)?;
        let gpu: &GpuResources = held.gpu(GPU0);
        let (ni, mi) = (s.n as i32, s.m as i32);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &h,
            ni,
            &c,
            ni,
            0.0,
            &mut t.half,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            &c,
            ni,
            &t.half,
            ni,
            0.0,
            &mut t.h_mo,
            mi,
        )?;
        let mut io = home(&mut t.h_io, "parameters' fourth derivative's");
        io[..s.m * s.m].fill(0.0);
        for p in 0..s.m {
            io[p * (s.m + 1)] = 1.0;
        }
        io = turn_read!(gpu.stream().upload(&mut t.x[0], io)?)?;
        t.h_io = Some(io);
        gpu.stream().copy_device(&mut t.jets[0], &roots)?;
        Ok(ParameterDerivative {
            t,
            pairs,
            sets: (alpha, beta),
            weights,
            rotations,
        })
    }

    /// A column's doubles: the packed pairs, `L R` of the roots' d, and a
    /// Θ a pair the [`Rotations`] makes a parameter at the weights.
    #[must_use]
    pub fn size(&self) -> usize {
        self.pairs.count() + self.t.roots.l * self.t.roots.r + self.rotations.slots(self.weights)
    }

    /// 𝒬(ζ, a, b, c) for the four columns `[ζ, a, b, c]` on gpu0, each
    /// [`Self::size`] long, on gpu0's stream with its reads (the module's
    /// "The parameters' fourth derivative"). Symmetric in the four.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        columns.iter().all(|v| v.len() == self.size()),
        "each column is one column of the parameters"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the columns, their jets, the sixteen densities and the partitions"
    )]
    pub fn value(&mut self, held: &mut Held<'_>, columns: [&Part<'_, f64>; 4]) -> Result<f64> {
        let s = self.t.fourth.shape;
        let Roots { l, r } = self.t.roots;
        let (m, o, a) = (s.m, s.o(), s.a);
        let (a2, a4, m2, lr) = (a * a, a.pow(4), m * m, l * r);
        let count = self.pairs.count();
        let slots = self.rotations.slots(self.weights);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, li, ri) = (m as i32, o as i32, l as i32, r as i32);
        let ParameterTenants {
            fourth,
            h_mo,
            x,
            jets,
            d,
            theta,
            ctv,
            dtv,
            g1,
            g2,
            work,
            z1,
            w1,
            d_occ,
            e1,
            h_io,
            h_acc,
            ..
        } = &mut *self.t;
        let mut io = home(h_io, "parameters' fourth derivative's");
        {
            let gpu: &GpuResources = held.gpu(GPU0);
            let (roots, ci_jets) = jets.split_at_mut(1);
            let roots = &roots[0];

            // 1. Each column's K, its d off every root and its Θ.
            for (i, v) in columns.iter().enumerate() {
                self.pairs
                    .unpack(gpu, &part(*v, 0, count), &mut x[1 << i])?;
                gpu.stream().copy_device(&mut d[i], &part(*v, count, lr))?;
                gpu.gemm(
                    OP_T, OP_N, ri, ri, li, 1.0, roots, li, &d[i], li, 0.0, ctv, ri,
                )?;
                gpu.gemm(
                    OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ctv, ri, 1.0, &mut d[i], li,
                )?;
                if slots == 0 {
                    gpu.stream().zero(&mut theta[i])?;
                } else {
                    io = turn_read!(gpu.stream().download(io, &part(*v, count + lr, slots))?)?;
                    let square = slots;
                    io[square..square + r * r].fill(0.0);
                    let mut at = 0;
                    for ((low, high), rotates) in (0..r)
                        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                        .zip(self.rotations.pairs(self.weights))
                    {
                        if rotates {
                            io[square + high + r * low] = io[at];
                            io[square + low + r * high] = -io[at];
                            at += 1;
                        }
                    }
                    io.copy_within(square..square + r * r, 0);
                    io = turn_read!(gpu.stream().upload(&mut theta[i], io)?)?;
                }
            }

            // 2. The jets past one column, by the subsets' size:
            //    X^S = (1/|S|) Σ_i K_i X^(S∖i), c^S likewise by A_i.
            for size in 2..=4_u32 {
                for set in (1..SUBSETS).filter(|set| set.count_ones() == size) {
                    let alpha = 1.0 / f64::from(size);
                    let (lower, upper) = x.split_at_mut(set);
                    let mut beta = 0.0;
                    for i in (0..4).filter(|i| set >> i & 1 == 1) {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            mi,
                            mi,
                            mi,
                            alpha,
                            &lower[1 << i],
                            mi,
                            &lower[set ^ (1 << i)],
                            mi,
                            beta,
                            &mut upper[0],
                            mi,
                        )?;
                        beta = 1.0;
                    }
                }
            }
            for size in 1..=4_u32 {
                for set in (1..SUBSETS).filter(|set| set.count_ones() == size) {
                    let alpha = 1.0 / f64::from(size);
                    let (lower, upper) = ci_jets.split_at_mut(set - 1);
                    let out = &mut upper[0];
                    gpu.stream().zero(out)?;
                    for i in (0..4).filter(|i| set >> i & 1 == 1) {
                        let from = set ^ (1 << i);
                        let v = if from == 0 { roots } else { &lower[from - 1] };
                        // A_i V = d_i (Cᵀ V) + C (Θ_i Cᵀ V − d_iᵀ V).
                        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, v, li, 0.0, ctv, ri)?;
                        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, &d[i], li, v, li, 0.0, dtv, ri)?;
                        gpu.gemm(
                            OP_N, OP_N, ri, ri, ri, 1.0, &theta[i], ri, &*ctv, ri, -1.0, dtv, ri,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, li, ri, ri, alpha, &d[i], li, &*ctv, ri, 1.0, out, li,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, li, ri, ri, alpha, roots, li, &*dtv, ri, 1.0, out, li,
                        )?;
                    }
                }
            }
            gpu.stream().zero(e1)?;
        }

        // 3. Each set Q of columns on the CI vectors: its density, then
        //    the partitions of the rest on the orbitals.
        let factorial = [24.0, 6.0, 2.0, 1.0, 1.0];
        let mut total = 0.0;
        let mut blocks = [([0; 4], 0); MOST_PARTITIONS];
        for q in 0..SUBSETS {
            let gpu: &GpuResources = held.gpu(GPU0);
            h_acc[..a2 + a4].fill(0.0);
            let mut omega = 0.0;
            let mut bra = q;
            loop {
                let ket = q ^ bra;
                if bra <= ket {
                    let pair = if bra == ket { 1.0 } else { 2.0 };
                    let (x_b, x_k) = (&jets[bra], &jets[ket]);
                    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, x_b, li, x_k, li, 0.0, ctv, ri)?;
                    io = turn_read!(gpu.stream().download(io, &*ctv)?)?;
                    for (root, w) in self.weights.iter().enumerate() {
                        omega += pair * w * io[root * (r + 1)];
                    }
                    for (root, &w) in self.weights.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let (b, k) = (part(x_b, root * l, l), part(x_k, root * l, l));
                        rdm::trans_rdm12(gpu, self.sets, CiLayout::Full, &b, &k, g1, g2, work)?;
                        let factor = pair * w;
                        io = turn_read!(gpu.stream().download(io, &*g1)?)?;
                        (h_acc[..a2].iter_mut())
                            .zip(&io[..a2])
                            .for_each(|(s, v)| *s += factor * v);
                        io = turn_read!(gpu.stream().download(io, &*g2)?)?;
                        (h_acc[a2..a2 + a4].iter_mut())
                            .zip(&io[..a4])
                            .for_each(|(s, v)| *s += factor * v);
                    }
                }
                if bra == 0 {
                    break;
                }
                bra = (bra - 1) & q;
            }
            let (gamma, gamma2) = h_acc[..a2 + a4].split_at(a2);
            // D over the occupied orbitals, for the one-electron part.
            {
                let mut fio = home(&mut fourth.h_io, "fourth derivative's");
                {
                    let (d_host, rest) = fio.split_at_mut(o * o);
                    occupied_rdms(
                        (s.nc, a),
                        (gamma, gamma2, omega),
                        (d_host, &mut rest[..o.pow(4)], &mut fourth.h_raw),
                    );
                }
                fio = turn_read!(gpu.stream().upload(d_occ, fio)?)?;
                fourth.h_io = Some(fio);
            }
            let rest = (SUBSETS - 1) ^ q;
            let n = partitions(rest, &mut blocks);
            for &(sets, k) in &blocks[..n] {
                // The blocks' jets, the identity past them.
                let at = |i: usize| part(&x[if i < k { sets[i] } else { 0 }], 0, m2);
                let (p0, p1, p2, p3) = (at(0), at(1), at(2), at(3));
                total += FourthDerivative { t: &mut *fourth }.value(
                    held,
                    (gamma, gamma2, omega),
                    [&p0, &p1, &p2, &p3],
                )? / factorial[k];
                if k <= 2 {
                    // 2 ⟨M₀ᵀ h M₁, D⟩ over the occupied columns, over (2 − k)!.
                    let gpu: &GpuResources = held.gpu(GPU0);
                    let scale = 2.0 / factorial[k + 2];
                    let (left, right) = (part(&p0, 0, m * o), part(&p1, 0, m * o));
                    gpu.gemm(
                        OP_N, OP_N, mi, oi, mi, 1.0, &*h_mo, mi, &right, mi, 0.0, z1, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, oi, oi, mi, 1.0, &left, mi, &*z1, mi, 0.0, w1, oi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        1,
                        1,
                        oi * oi,
                        scale,
                        &*w1,
                        oi * oi,
                        &*d_occ,
                        oi * oi,
                        1.0,
                        e1,
                        1,
                    )?;
                }
            }
        }
        let gpu: &GpuResources = held.gpu(GPU0);
        io = turn_read!(gpu.stream().download(io, &*e1)?)?;
        total += io[0];
        *h_io = Some(io);
        Ok(total)
    }
}
