//! The closed-shell orbital Hessian's product on gpu0, over a J/K pass its
//! caller hands it: the CPHF's operator, and the stability check's, singlet
//! and triplet.

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, JkSum};

use crate::{GPU0, LEFT, OP_N, OP_T};

/// A pair `ε_a − ε_i` at or under this is left unscaled by the
/// preconditioner `(ε_a − ε_i)⁻¹`: above an aufbau RHF's gap it guards
/// only a non-aufbau one (`cpp-final:src/response/cphf`'s
/// `kCphfDenominatorFloor`).
pub const DENOMINATOR_FLOOR: f64 = 1e-8;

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
    gap: Part<'a, f64>,
    weights: &'a [f64],
    fp32: bool,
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
            gap,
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
    /// half`, everything on gpu0's stream.
    ///
    /// # Errors
    /// `jk`'s or an enqueue's failure.
    #[debug_requires(
        le!(1, m) && le!(m, sums.len())
            && le!((self.n - self.o) * self.o * m, input.len())
            && le!((self.n - self.o) * self.o * m, output.len())
            && le!(self.n * self.o * m, left.len())
            && le!(self.n * self.o * m, half.len())
            && le!(2 * sums.len() * sums.len(), self.weights.len()),
        "a column and at most the sums, and every block and the weights hold them"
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
        gpu.dgmm(LEFT, vo_i, mi, input, vo_i, &self.gap, output, vo_i)?;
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
