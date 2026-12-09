//! The orbital Hessian's product on gpu0, over a J/K pass its caller
//! hands it: the closed shell's, the CPHF's operator, and the stability
//! check's, singlet and triplet, and ROHF's and UHF's, the check's at an
//! open shell (`open`); and its tenants of the loop's layout, TRAH's and the
//! instability follow's ([`HessianSpans`]), with the diagonal each is
//! handed.

mod open;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Density, JkSum};

use crate::{GPU0, LEFT, OP_N, OP_T};
use fb_orbital_opt::DENOMINATOR_FLOOR;

/// The closed-shell orbital Hessian M at orbitals C, on gpu0: for a block
/// of `n_vir × n_occ` columns U, element `U_ai` at `a + n_vir i`,
///
/// ```text
/// (M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai,
/// D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ),  G = J − ½ K,
/// ```
///
/// the real singlet Hessian `A + B` of the RHF energy in the rotations
/// `κ_ai`, `M_ai,bj = δ_ab δ_ij (ε_a − ε_i) + 4 (ai|bj) − (ab|ij) −
/// (aj|bi)` at canonical orbitals; PySCF's `newton_ah.gen_g_hop_rhf`
/// Hessian is `2 M`. D_U is a left factor against C_o
/// ([`Density::Shared`]): `L = 2 C_v U`, so one J/K pass over the block's
/// left factors gives every column's G. The CPHF of the Hessian solves
/// `M U = B` with it, and the stability check finds its lowest
/// eigenvalues.
///
/// **The triplet mode.** At [`OrbitalHessian::triplet_weights`] the same
/// product is the real triplet Hessian `M_T`, the RHF → UHF instability
/// operator: D_U is then a spin density, whose G has no Coulomb term,
///
/// ```text
/// (M_T U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G_T(D_U) C_o]_ai,  G_T = −½ K,
/// M_T,ai,bj = δ_ab δ_ij (ε_a − ε_i) − (ab|ij) − (aj|bi),
/// ```
///
/// PySCF's `stability._gen_hop_rhf_external` RHF → UHF product, which
/// `stability(external=True)` diagonalizes, itself (not twice it). The
/// weights are the mode: J's block zero, K's −½.
///
/// **The open mode**, ROHF's Hessian at an open shell
/// ([`OrbitalHessian::open`]), and **the external mode**, UHF's at the
/// same orbitals ([`OrbitalHessian::external`]), are the module `open`'s,
/// documented at their constructors.
///
/// It borrows what the product reads; the buffers it writes are the
/// caller's, so one caller may lend them to other work between products.
/// The J/K pass is a function with `Eri::build_jk`'s shape (densities,
/// whether fp32, sums), the caller's manager; it is asked for the fp64
/// pass unless [`OrbitalHessian::with_fp32`] says otherwise.
#[derive(Clone, Copy)]
pub struct OrbitalHessian<'a> {
    n: usize,
    o: usize,
    c_o: Part<'a, f64>,
    c_v: Part<'a, f64>,
    diagonal: Diagonal<'a>,
    weights: &'a [f64],
    fp32: bool,
}

/// What the product's one-electron part reads.
#[derive(Clone, Copy)]
enum Diagonal<'a> {
    /// The closed shell's gaps `ε_a − ε_i` at `a + n_vir i`.
    Gaps(Part<'a, f64>),
    /// The open shell's: its `n_beta` doubly occupied orbitals, C's
    /// columns from them on, the spin Fock matrices in the MO basis,
    /// `n²` each ([`OrbitalHessian::spin_fock`]), and whether the product
    /// is the external mode's, UHF's ([`OrbitalHessian::external`]).
    Open {
        beta: usize,
        c_sv: Part<'a, f64>,
        fock: (Part<'a, f64>, Part<'a, f64>),
        external: bool,
    },
}

impl<'a> OrbitalHessian<'a> {
    /// M at `n` AOs and `o` occupied orbitals: `c_o` and `c_v`, C's first
    /// `o` and last `n − o` columns, `gap` the `(n − o) o` differences
    /// `ε_a − ε_i` at `a + (n − o) i`, all on gpu0; `weights` the J/K
    /// weights of a pass of `w` densities each its own sum
    /// ([`OrbitalHessian::weights`]), `w` the sums the caller lends each
    /// product.
    #[debug_requires(
        le!(1, o) && le!(o + 1, n)
            && le!(n * o, c_o.len())
            && le!(n * (n - o), c_v.len())
            && le!((n - o) * o, gap.len()),
        "an occupied and a virtual orbital, and C's blocks and the gaps hold them"
    )]
    #[must_use]
    pub fn new(
        (n, o): (usize, usize),
        (c_o, c_v): (Part<'a, f64>, Part<'a, f64>),
        gap: Part<'a, f64>,
        weights: &'a [f64],
    ) -> Self {
        OrbitalHessian {
            n,
            o,
            c_o,
            c_v,
            diagonal: Diagonal::Gaps(gap),
            weights,
            fp32: false,
        }
    }

    /// The same M, its J/K pass asked in fp32 when `fp32` (`build_jk`'s
    /// fp32 pass, about `ε_f32` of G off the fp64 one): the Z-vector's
    /// early sweeps' product (`docs/mp2_gradient.md`, "The Z-vector").
    #[must_use]
    pub fn with_fp32(self, fp32: bool) -> Self {
        OrbitalHessian { fp32, ..self }
    }

    /// The J/K weights of a pass of `w` densities, each its own sum, into
    /// `into`, `2 w²`: the `w` identity, J's, then it times −½, K's. The
    /// singlet M's.
    #[debug_requires(le!(2 * w * w, into.len()), "into holds the two w × w blocks")]
    pub fn weights(into: &mut [f64], w: usize) {
        fill(into, w, 1.0);
    }

    /// The triplet `M_T`'s weights (the type's "The triplet mode"), as
    /// [`OrbitalHessian::weights`] with J's block zero:
    ///
    /// ```
    /// use fb_scf::OrbitalHessian;
    ///
    /// let (mut singlet, mut triplet) = ([0.0; 8], [0.0; 8]);
    /// OrbitalHessian::weights(&mut singlet, 2);
    /// OrbitalHessian::triplet_weights(&mut triplet, 2);
    /// assert_eq!(singlet, [1.0, 0.0, 0.0, 1.0, -0.5, 0.0, 0.0, -0.5]);
    /// assert_eq!(triplet, [0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5]);
    /// ```
    #[debug_requires(le!(2 * w * w, into.len()), "into holds the two w × w blocks")]
    pub fn triplet_weights(into: &mut [f64], w: usize) {
        fill(into, w, 0.0);
    }

    /// `output = M input` for the `m` columns of `input`, side by side:
    /// `left = 2 C_v U` (`n × o m`), one J/K pass by `jk` over the `m`
    /// densities `L C_oᵀ + C_o Lᵀ` into the first `m` of `sums` (each
    /// `n²`), `half = G C_o` (`n × o m`), then `(ε_a − ε_i) ∘ U + C_vᵀ
    /// half`, everything on gpu0's stream. In the open mode the product
    /// is ROHF's, and in the external mode UHF's, each column two densities
    /// ([`OrbitalHessian::open`], [`OrbitalHessian::external`]).
    ///
    /// # Errors
    /// `jk`'s or an enqueue's failure.
    #[debug_requires(
        le!(1, m) && le!(self.densities(m), sums.len())
            && le!(self.order() * m, input.len())
            && le!(self.order() * m, output.len())
            && le!(self.n * self.o * self.densities(m), left.len())
            && le!(self.n * self.o * self.densities(m), half.len())
            && le!(2 * sums.len() * sums.len(), self.weights.len()),
        "a column's densities at most the sums, and every block and the weights hold them"
    )]
    pub fn apply<F>(
        &self,
        held: &mut Held<'_>,
        jk: &mut F,
        (left, half, sums): (
            &mut DeviceScratch<'_, f64>,
            &mut DeviceScratch<'_, f64>,
            &mut [DeviceScratch<'_, f64>],
        ),
        (input, m): (&Part<'_, f64>, usize),
        output: &mut PartMut<'_, f64>,
    ) -> Status
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let Diagonal::Gaps(gap) = self.diagonal else {
            return self.apply_open(held, jk, (left, half, sums), (input, m), output);
        };
        let (n, o) = (self.n, self.o);
        let (v, no) = (n - o, n * o);
        let vo = v * o;
        // In range: the caller's layout held each block of m columns to i32.
        let (ni, oi, vi, vo_i, mi) = (n as i32, o as i32, v as i32, vo as i32, m as i32);
        held.gpu(GPU0).gemm(
            OP_N,
            OP_N,
            ni,
            oi * mi,
            vi,
            2.0,
            &self.c_v,
            ni,
            input,
            vi,
            0.0,
            left,
            ni,
        )?;
        self.two_electron(held, jk, (&*left, m), sums)?;
        let gpu = held.gpu(GPU0);
        for (c, sum) in sums.iter().take(m).enumerate() {
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                oi,
                ni,
                1.0,
                sum,
                ni,
                &self.c_o,
                ni,
                0.0,
                &mut part_mut(half, c * no, no),
                ni,
            )?;
        }
        gpu.dgmm(LEFT, vo_i, mi, input, vo_i, &gap, output, vo_i)?;
        gpu.gemm(
            OP_T,
            OP_N,
            vi,
            oi * mi,
            ni,
            1.0,
            &self.c_v,
            ni,
            &*half,
            ni,
            1.0,
            output,
            vi,
        )
    }

    /// `G = J − ½ K` (`G_T = −½ K` at the triplet weights) of the first
    /// `m` densities `L_c C_oᵀ + C_o L_cᵀ`, `L_c` the `n × o` blocks of
    /// `left`, into `sums[c]`: one J/K pass by `jk`, each density its own
    /// sum, at the weights' first `m` columns. The product's two-electron
    /// part, and any other left factors' G against C_o (the Hessian's
    /// `C_o S^x_oo`).
    ///
    /// # Errors
    /// `jk`'s failure.
    #[debug_requires(
        le!(1, m) && le!(m, sums.len())
            && le!(self.n * self.o * m, left.len())
            && le!(2 * sums.len() * sums.len(), self.weights.len()),
        "a density and at most the sums, and left and the weights hold them"
    )]
    pub fn two_electron<F>(
        &self,
        held: &mut Held<'_>,
        jk: &mut F,
        (left, m): (&DeviceScratch<'_, f64>, usize),
        sums: &mut [DeviceScratch<'_, f64>],
    ) -> Status
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let (n, o, w) = (self.n, self.o, sums.len());
        let no = n * o;
        let (eye, minus_half) = self.weights.split_at(w * w);
        #[allow(
            clippy::disallowed_methods,
            reason = "a pass's densities and sums, at most the sums lent"
        )]
        let densities: Vec<Density<'_>> = (0..m)
            .map(|c| Density::Shared(part(left, c * no, no), self.c_o, o))
            .collect();
        let mut into: Vec<JkSum<'_, '_>> = (sums.iter_mut().take(m).enumerate())
            .map(|(c, sum)| JkSum {
                j: &eye[c * w..c * w + m],
                k: &minus_half[c * w..c * w + m],
                into: part_mut(sum, 0, n * n),
            })
            .collect();
        jk(held, (&densities, self.fp32), &mut into)
    }
}

/// The tenants of a solver's [`OrbitalHessian`] product in the loop's
/// layout, TRAH's or the follow's, at `n` AOs and `o` occupied orbitals:
/// on gpu0 M's diagonal, the gaps `ε_a − ε_i` at `a + n_vir i`, and their
/// floored inverse after them, and the product's left
/// factors and `G C_o` blocks at a pass of `w` densities, `n n_occ` each,
/// and its `w` sums, `n²` each; pinned, the pass's J/K weights' host end
/// and, with the host's, ε's and the diagonal's. The loop builds the
/// product over them and hands the solver it and the diagonal
/// ([`HessianTenants`]).
pub(crate) struct HessianSpans {
    dims: (usize, usize),
    diagonal: Span<f64>,
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    h_weights: Span<f64>,
    h_epsilon: Option<Span<f64>>,
    h_diagonal: Option<Span<f64>>,
}

impl HessianSpans {
    /// The spans at `n` AOs, `o` occupied orbitals and a pass of `w`
    /// densities, after the loop's in `dev` and `pin`; with `host`, the
    /// diagonal formed on the host ([`HessianTenants::host_gaps`], the
    /// follow's), else on gpu0 ([`HessianTenants::device_gaps`], TRAH's). The
    /// caller's layout held a pass's `w n n_occ` to the BLAS's `i32`.
    #[debug_requires(
        lt!(0, o) && lt!(o, n) && le!(1, w),
        "an occupied and a virtual orbital, as GDM's spans refused, and a density a pass"
    )]
    pub(crate) fn new(
        dev: &mut Layout,
        pin: &mut Layout,
        (n, o): (usize, usize),
        w: usize,
        host: bool,
    ) -> Self {
        let vo = (n - o) * o;
        HessianSpans {
            dims: (n, o),
            diagonal: dev.span(2 * vo),
            left: dev.span(n * o * w),
            half: dev.span(n * o * w),
            sums: (0..w).map(|_| dev.span(n * n)).collect(),
            h_weights: pin.span(2 * w * w),
            h_epsilon: host.then(|| pin.span(n)),
            h_diagonal: host.then(|| pin.span(2 * vo)),
        }
    }

    /// The tenants, carved from `scratch` once a run, the singlet M's
    /// weights written ([`OrbitalHessian::weights`]).
    pub(crate) fn carve<'a>(self, scratch: &'a Lease<'_>) -> HessianTenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let mut h_weights = pin(self.h_weights);
        OrbitalHessian::weights(&mut h_weights, self.sums.len());
        HessianTenants {
            dims: self.dims,
            diagonal: dev(self.diagonal),
            left: dev(self.left),
            half: dev(self.half),
            sums: self.sums.into_iter().map(dev).collect(),
            h_weights,
            h_epsilon: self.h_epsilon.map(pin),
            h_diagonal: self.h_diagonal.map(pin),
        }
    }
}

/// A solver's product tenants for one run ([`HessianSpans::carve`]): the
/// loop forms M's diagonal in them, builds the [`OrbitalHessian`] over
/// the diagonal's gaps and the weights, and lends it the left factors,
/// blocks and sums.
pub(crate) struct HessianTenants<'a> {
    dims: (usize, usize),
    /// The gaps `ε_a − ε_i`, then their floored inverse.
    pub(crate) diagonal: DeviceScratch<'a, f64>,
    pub(crate) left: DeviceScratch<'a, f64>,
    pub(crate) half: DeviceScratch<'a, f64>,
    pub(crate) sums: Vec<DeviceScratch<'a, f64>>,
    pub(crate) h_weights: PinnedScratch<'a, f64>,
    /// The host ends of copies, home between them.
    h_epsilon: Option<PinnedScratch<'a, f64>>,
    h_diagonal: Option<PinnedScratch<'a, f64>>,
}

impl HessianTenants<'_> {
    /// The gaps `ε_a − ε_i` and their floored inverse into the diagonal on
    /// gpu0's stream, from the orbital energies `epsilon` (occupied, then
    /// virtual) and the ones at `ones`' head, at least `max(n_occ,
    /// n_vir)`: the gaps by two rank-one gemms, their inverse as the
    /// square of the recipes' inverse square root, 0 at a pair at or under
    /// [`DENOMINATOR_FLOOR`], taken in the left factors' tenant, which the
    /// product writes before it reads; no host read. TRAH's, its
    /// preconditioner's tail the inverse.
    ///
    /// # Errors
    /// An enqueue's failure.
    #[debug_requires(
        le!(self.dims.0, epsilon.len()) && le!(self.dims.0, ones.len()),
        "ε holds every orbital and the ones every row"
    )]
    pub(crate) fn device_gaps(
        &mut self,
        gpu: &GpuResources,
        (epsilon, ones): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    ) -> Status {
        let (n, o) = self.dims;
        let v = n - o;
        // In range: the layout refused an n² past i32.
        let (vi, oi) = (v as i32, o as i32);
        let (e_o, e_v) = (part(epsilon, 0, o), part(epsilon, o, v));
        let (ones_o, ones_v) = (part(ones, 0, o), part(ones, 0, v));
        let vo = v * o;
        let gaps = &mut part_mut(&mut self.diagonal, 0, vo);
        gpu.gemm(
            OP_N, OP_T, vi, oi, 1, 1.0, &e_v, vi, &ones_o, oi, 0.0, gaps, vi,
        )?;
        gpu.gemm(
            OP_N, OP_T, vi, oi, 1, -1.0, &ones_v, vi, &e_o, oi, 1.0, gaps, vi,
        )?;
        let root = &mut part_mut(&mut self.left, 0, vo);
        gpu.stream()
            .copy_device(root, &part(&self.diagonal, 0, vo))?;
        fb_recipes::inverse_sqrt(gpu, root, DENOMINATOR_FLOOR)?;
        let (root, voi) = (part(&self.left, 0, vo), vo as i32);
        gpu.dgmm(
            LEFT,
            voi,
            1,
            &root,
            voi,
            &root,
            &mut part_mut(&mut self.diagonal, vo, vo),
            voi,
        )
    }

    /// The gaps and their floored inverse into the diagonal from the
    /// orbital energies `epsilon` on gpu0, which the eigensolve that left
    /// them vouches for with `info`: ε and the flag read through `h_info`,
    /// one wait; the two formed on the host by [`gaps`](crate::gaps) and
    /// uploaded, read alone. The follow's, its host pair then
    /// [`HessianTenants::host_diagonal`]'s. `h_info`, handed back.
    ///
    /// # Errors
    /// An enqueue's or a read's failure; `Numerical` for a failed
    /// eigensolve, naming `[scf] follow_instability`.
    ///
    /// # Panics
    /// If the spans were laid out without the host's, or an earlier
    /// call's read failed, which took a host end with it.
    pub(crate) fn host_gaps<'p>(
        &mut self,
        held: &mut Held<'_>,
        (epsilon, info): (&impl DeviceSlice<f64>, &impl DeviceSlice<i32>),
        h_info: PinnedScratch<'p, i32>,
    ) -> Result<PinnedScratch<'p, i32>> {
        let (n, o) = self.dims;
        let h_epsilon = self
            .h_epsilon
            .take()
            .expect("ε's host end is home: laid out on the host, no earlier read failed");
        let mut h_diagonal = self
            .h_diagonal
            .take()
            .expect("the diagonal's host end is home: no earlier read failed");
        let on = held.gpu(GPU0).stream();
        let read = on
            .download(h_epsilon, &part(epsilon, 0, n))?
            .join(on.download(h_info, info)?)?;
        let (h_epsilon, h_info) = turn_read!(read)?;
        if h_info[0] != 0 {
            return Err(Error::numerical(format!(
                "scf: the converged F's syevd before [scf] follow_instability: info = {}",
                h_info[0]
            )));
        }
        let vo = (n - o) * o;
        crate::gaps(&h_epsilon, o, h_diagonal.split_at_mut(vo));
        self.h_epsilon = Some(h_epsilon);
        // Read alone, at a stream the read above left idle: the
        // diagonal's host end comes home for the next follow.
        let up = held
            .gpu(GPU0)
            .stream()
            .upload(&mut self.diagonal, h_diagonal)?;
        self.h_diagonal = Some(turn_read!(up)?);
        Ok(h_info)
    }

    /// The host's gaps and their floored inverse, `n_vir n_occ` each, as
    /// the last [`HessianTenants::host_gaps`] formed them.
    ///
    /// # Panics
    /// If the spans were laid out without the host's, or a read failed.
    pub(crate) fn host_diagonal(&self) -> (&[f64], &[f64]) {
        let (n, o) = self.dims;
        self.h_diagonal
            .as_deref()
            .expect("the diagonal's host end is home: laid out on the host, no read failed")
            .split_at((n - o) * o)
    }
}

/// The two `w × w` blocks of `into`: `coulomb` times the identity, J's,
/// then −½ times it, K's.
fn fill(into: &mut [f64], w: usize, coulomb: f64) {
    for (j, row) in into.chunks_exact_mut(w).take(2 * w).enumerate() {
        let (density, scale) = (j % w, if j < w { coulomb } else { -0.5 });
        for (i, value) in row.iter_mut().enumerate() {
            *value = if i == density { scale } else { 0.0 };
        }
    }
}
