//! The orbital Hessian's open mode, ROHF's at an open shell, and its
//! external mode, UHF's at the same orbitals: their constructors, their
//! spin Fock matrices, their weights and their products
//! ([`OrbitalHessian::open`] has the equations).

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, JkSum};
use fb_recipes::congruence;

use super::{Diagonal, OrbitalHessian};
use crate::{GPU0, OP_N, OP_T, Occupations, blas_dims};

/// `of` from element `at` on: a block of a column-major matrix whose
/// first element is `at`, as far as `of` goes.
fn tail<'b>(of: &'b Part<'_, f64>, at: usize) -> Part<'b, f64> {
    part(of, at, of.len() - at)
}

/// C's blocks an open shell's operator reads, on gpu0.
#[derive(Clone, Copy)]
pub struct OpenOrbitals<'a> {
    /// C's first `n_alpha` columns.
    pub c_o: Part<'a, f64>,
    /// C's last `n − n_alpha` columns.
    pub c_v: Part<'a, f64>,
    /// C's last `n − n_beta` columns.
    pub c_sv: Part<'a, f64>,
}

/// The matrices [`OrbitalHessian::spin_fock`] writes, `n²` each on gpu0.
pub struct SpinFock<'a, 't> {
    /// `F^α` in the MO basis.
    pub fa: &'a mut DeviceScratch<'t, f64>,
    /// `F^β` in the MO basis.
    pub fb: &'a mut DeviceScratch<'t, f64>,
    /// The caller's scratch, δ's.
    pub delta: &'a mut DeviceScratch<'t, f64>,
    /// The caller's scratch.
    pub t: &'a mut DeviceScratch<'t, f64>,
}

/// A closed shell's occupations at `n` orbitals, `o` of them occupied.
fn closed(n: usize, o: usize) -> Occupations {
    Occupations {
        n,
        alpha: o,
        beta: o,
    }
}

impl<'a> OrbitalHessian<'a> {
    /// The operator's occupations at `beta` beta electrons.
    fn occupations(&self, beta: usize) -> Occupations {
        Occupations {
            n: self.n,
            alpha: self.o,
            beta,
        }
    }

    /// ROHF's orbital Hessian `M_RO` at orbitals C, `n` AOs, its first
    /// `n_beta` columns doubly occupied (`C_c`), the next `n_alpha −
    /// n_beta` singly (`C_s`) and the rest virtual (`C_v`): the UHF
    /// Hessian restricted to the rotations both spins share, closed →
    /// open `κ_ti` (beta's alone), closed → virtual `κ_ai` (both spins',
    /// summed) and open → virtual `κ_at` (alpha's alone). Alpha's
    /// rotations are `x^α = [κ_ai κ_at]`, `n_vir × n_alpha`, from its
    /// virtual orbitals to its occupied ones `C_α = [C_c C_s]`; beta's
    /// `x^β = [κ_ti; κ_ai]`, `(n − n_beta) × n_beta`, from `C_sv = [C_s C_v]`
    /// to `C_c`; and
    ///
    /// ```text
    /// (H_σ x^σ)  = F^σ_vv x^σ − x^σ F^σ_oo + C_vσᵀ (J(D_α + D_β) − K(D_σ)) C_oσ,
    /// D_σ       = C_vσ x^σ C_oσᵀ + C_oσ x^σᵀ C_vσᵀ,
    /// M_RO κ    = [H_β x^β ; H_α x^α's κ_at block], H_α x^α's κ_ai block added to H_β x^β's,
    /// ```
    ///
    /// `F^σ` the spin Fock matrices `H + J − K(D_σ)` in the MO basis
    /// ([`OrbitalHessian::spin_fock`]), over the blocks of each spin's
    /// occupied and virtual orbitals. PySCF's `newton_ah.gen_g_hop_rohf`
    /// product, the gradient's terms left out as there;
    /// `stability.rohf_internal`, which `stability(internal=True)` calls
    /// at an ROHF solution, diagonalizes `2 M_RO`.
    ///
    /// **Its layout.** A rotation is `x^β` column-major, then `κ_at`,
    /// `n_vir × (n_alpha − n_beta)` column-major,
    /// [`OrbitalHessian::rotations`] in all: `x^α`'s closed columns are
    /// `x^β`'s rows from `n_alpha − n_beta` on.
    ///
    /// **Two densities a column**, each a left factor against `C_α`
    /// ([`Density::Shared`], whose densities of a pass share their right
    /// factor): `L_α = C_v x^α`, and `L_β = C_sv x^β` with zero columns on
    /// the open ones. A pass of `m` columns is `2 m` densities, alpha's
    /// and beta's in turn, into as many sums at
    /// [`OrbitalHessian::open_weights`]; the left factors and the `G C_o`
    /// blocks [`OrbitalHessian::apply`] is lent are `n n_alpha` a density.
    /// `fa` and `fb` are `F^α` and `F^β` in the MO basis, on gpu0;
    /// `weights` a pass's of `w` densities.
    #[debug_requires(
        le!(1, occ.beta) && le!(occ.beta + 1, occ.alpha) && le!(occ.alpha + 1, occ.n)
            && le!(occ.n * occ.alpha, c.c_o.len())
            && le!(occ.n * (occ.n - occ.alpha), c.c_v.len())
            && le!(occ.n * (occ.n - occ.beta), c.c_sv.len())
            && le!(occ.n * occ.n, fa.len())
            && le!(occ.n * occ.n, fb.len()),
        "a doubly and a singly occupied and a virtual orbital, and C's blocks and F hold them"
    )]
    #[must_use]
    pub fn open(
        occ: Occupations,
        c: OpenOrbitals<'a>,
        fa: Part<'a, f64>,
        fb: Part<'a, f64>,
        weights: &'a [f64],
    ) -> Self {
        OrbitalHessian {
            n: occ.n,
            o: occ.alpha,
            c_o: c.c_o,
            c_v: c.c_v,
            diagonal: Diagonal::Open {
                beta: occ.beta,
                c_sv: c.c_sv,
                fock: (fa, fb),
                external: false,
            },
            weights,
            fp32: false,
        }
    }

    /// The external mode: UHF's orbital Hessian `M_U` at the same ROHF
    /// orbitals, the ROHF → UHF instability operator, over every rotation
    /// of each spin on its own, `x^α` and `x^β` of
    /// [`OrbitalHessian::open`]'s equations independent,
    ///
    /// ```text
    /// M_U [x^α; x^β] = [H_α x^α; H_β x^β],
    /// ```
    ///
    /// PySCF's `newton_ah.gen_g_hop_uhf` product at the ROHF solution taken
    /// as UHF's, whose double `stability.uhf_internal` diagonalizes (its
    /// `rohf_external` is not implemented). Its rotations are `n_vir
    /// n_alpha + (n − n_beta) n_beta`, the closed-shell count of each spin
    /// ([`OrbitalHessian::rotations`] at `n_alpha` of both spins, plus at
    /// `n_beta` of both); a rotation is `x^α`, `n_vir × n_alpha` column-major, then
    /// `x^β`, `(n − n_beta) × n_beta`. Its densities, weights, spin Fock
    /// matrices and arguments are the open mode's.
    #[debug_requires(
        le!(1, occ.beta) && le!(occ.beta + 1, occ.alpha) && le!(occ.alpha + 1, occ.n)
            && le!(occ.n * occ.alpha, c.c_o.len())
            && le!(occ.n * (occ.n - occ.alpha), c.c_v.len())
            && le!(occ.n * (occ.n - occ.beta), c.c_sv.len())
            && le!(occ.n * occ.n, fa.len())
            && le!(occ.n * occ.n, fb.len()),
        "a doubly and a singly occupied and a virtual orbital, and C's blocks and F hold them"
    )]
    #[must_use]
    pub fn external(
        occ: Occupations,
        c: OpenOrbitals<'a>,
        fa: Part<'a, f64>,
        fb: Part<'a, f64>,
        weights: &'a [f64],
    ) -> Self {
        OrbitalHessian {
            diagonal: Diagonal::Open {
                beta: occ.beta,
                c_sv: c.c_sv,
                fock: (fa, fb),
                external: true,
            },
            ..Self::open(occ, c, fa, fb, weights)
        }
    }

    /// The rotations of the Hessian at `occ`: `n_vir n_occ` for a closed shell, and for
    /// an open one ([`OrbitalHessian::open`]) closed → open, closed →
    /// virtual and open → virtual.
    ///
    /// ```
    /// use fb_scf::{Occupations, OrbitalHessian};
    ///
    /// let (n, alpha) = (24, 5);
    /// let closed = Occupations { n, alpha, beta: 5 };
    /// assert_eq!(OrbitalHessian::rotations(closed), 19 * 5);
    /// // The water cation: 4 doubly occupied, 1 singly, 19 virtual.
    /// let cation = Occupations { n, alpha, beta: 4 };
    /// assert_eq!(OrbitalHessian::rotations(cation), 4 * 1 + 4 * 19 + 1 * 19);
    /// ```
    #[debug_requires(le!(occ.beta, occ.alpha) && le!(occ.alpha, occ.n), "the occupations fit")]
    #[must_use]
    pub fn rotations(occ: Occupations) -> usize {
        (occ.n - occ.beta) * occ.beta + (occ.n - occ.alpha) * (occ.alpha - occ.beta)
    }

    /// The open mode's J/K weights of a pass of `w` densities, alpha's and
    /// beta's of each column in turn, each its own sum, into `into`, `2
    /// w²`: J's block a column's two densities in each of its sums, K's
    /// −1 on each sum's own density, so the sums are `J(D_α + D_β) −
    /// K(D_σ)`.
    ///
    /// ```
    /// use fb_scf::OrbitalHessian;
    ///
    /// let mut weights = [0.0; 8];
    /// OrbitalHessian::open_weights(&mut weights, 2);
    /// assert_eq!(weights, [1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0]);
    /// ```
    #[debug_requires(le!(2 * w * w, into.len()), "into holds the two w × w blocks")]
    pub fn open_weights(into: &mut [f64], w: usize) {
        for (j, row) in into.chunks_exact_mut(w).take(2 * w).enumerate() {
            let sum = j % w;
            for (i, value) in row.iter_mut().enumerate() {
                *value = match (j < w, i / 2 == sum / 2, i == sum) {
                    (true, true, _) => 1.0,
                    (false, _, true) => -1.0,
                    _ => 0.0,
                };
            }
        }
    }

    /// The spin Fock matrices `F^α` and `F^β` in the MO basis into
    /// `into.fa` and `into.fb`, the blocks [`OrbitalHessian::open`] reads
    /// exact, from C and the loop's Roothaan matrix `roothaan` (PySCF's,
    /// `fb_scf`'s crate doc), all on gpu0: that matrix is `F_c = (F^α +
    /// F^β)/2` but on its closed–open block, `F^β`'s, and its open–virtual
    /// one, `F^α`'s, so with `δ = (F^α − F^β)/2 = −½ K(C_s C_sᵀ)`, one J/K
    /// call by `jk` into `into.delta`,
    ///
    /// ```text
    /// F^α = Cᵀ (F_R + δ) C, its closed–open blocks plus δ's again,
    /// F^β = Cᵀ (F_R − δ) C, its open–virtual blocks less δ's again;
    /// ```
    ///
    /// each other block of either is off, and unread.
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's `i32`;
    /// `jk`'s or an enqueue's failure.
    #[debug_requires(
        le!(1, occ.beta) && le!(occ.beta + 1, occ.alpha) && le!(occ.alpha + 1, occ.n)
            && le!(occ.n * occ.n, c.len()) && le!(occ.n * occ.n, roothaan.len())
            && le!(occ.n * occ.n, into.fa.len()) && le!(occ.n * occ.n, into.fb.len())
            && le!(occ.n * occ.n, into.delta.len()) && le!(occ.n * occ.n, into.t.len()),
        "the occupations fit, and every matrix holds n²"
    )]
    pub fn spin_fock<F>(
        held: &mut Held<'_>,
        jk: &mut F,
        occ: Occupations,
        c: &impl DeviceSlice<f64>,
        roothaan: &impl DeviceSlice<f64>,
        into: SpinFock<'_, '_>,
    ) -> Status
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let (n, n_alpha, n_beta) = (occ.n, occ.alpha, occ.beta);
        let SpinFock { fa, fb, delta, t } = into;
        let (s, v, n2) = (n_alpha - n_beta, n - n_alpha, n * n);
        let c_s = part(c, n * n_beta, n * s);
        // D = 2 C_s C_sᵀ as a left factor against itself, so δ is K's −¼.
        let mut into = [JkSum {
            j: &[0.0],
            k: &[-0.25],
            into: part_mut(delta, 0, n2),
        }];
        jk(held, (&[Density::Shared(c_s, c_s, s)], false), &mut into)?;
        let [ni, ci, si, vi] = blas_dims([n, n_beta, s, v])?;
        let gpu = held.gpu(GPU0);
        // t = δ C, then delta = F_R C, δ read, and fa = Cᵀ F_R C.
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, delta, ni, c, ni, 0.0, t, ni)?;
        let (c_t, c_n) = ((OP_T, c), (OP_N, c));
        congruence(gpu, (n, n, n, n), c_t, roothaan, c_n, (1.0, 0.0), delta, fa)?;
        gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, c, ni, t, ni, 1.0, fa, ni)?;
        gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, c, ni, delta, ni, 0.0, fb, ni)?;
        gpu.gemm(OP_T, OP_N, ni, ni, ni, -1.0, c, ni, t, ni, 1.0, fb, ni)?;
        // Each block's first element at row r, column k: r + n k.
        let (c_c, c_v) = (part(c, 0, n * n_beta), part(c, n * n_alpha, n * v));
        let t_c = part(&*t, 0, n * n_beta);
        let t_s = part(&*t, n * n_beta, n * s);
        let t_v = part(&*t, n * n_alpha, n * v);
        let at = |r: usize, k: usize| (r + n * k, n2 - r - n * k);
        let (r, len) = at(0, n_beta);
        let fa_cs = &mut part_mut(fa, r, len);
        gpu.gemm(
            OP_T, OP_N, ci, si, ni, 1.0, &c_c, ni, &t_s, ni, 1.0, fa_cs, ni,
        )?;
        let (r, len) = at(n_beta, 0);
        let fa_sc = &mut part_mut(fa, r, len);
        gpu.gemm(
            OP_T, OP_N, si, ci, ni, 1.0, &c_s, ni, &t_c, ni, 1.0, fa_sc, ni,
        )?;
        let (r, len) = at(n_beta, n_alpha);
        let fb_sv = &mut part_mut(fb, r, len);
        gpu.gemm(
            OP_T, OP_N, si, vi, ni, -1.0, &c_s, ni, &t_v, ni, 1.0, fb_sv, ni,
        )?;
        let (r, len) = at(n_alpha, n_beta);
        let fb_vs = &mut part_mut(fb, r, len);
        gpu.gemm(
            OP_T, OP_N, vi, si, ni, -1.0, &c_v, ni, &t_s, ni, 1.0, fb_vs, ni,
        )
    }

    /// The operator's order: its rotations.
    pub(super) fn order(&self) -> usize {
        match self.diagonal {
            Diagonal::Gaps(_) => (self.n - self.o) * self.o,
            Diagonal::Open {
                beta,
                external: true,
                ..
            } => Self::rotations(closed(self.n, self.o)) + Self::rotations(closed(self.n, beta)),
            Diagonal::Open { beta, .. } => Self::rotations(self.occupations(beta)),
        }
    }

    /// The densities of a pass of `m` columns: one a column, two in the
    /// open mode.
    pub(super) fn densities(&self, m: usize) -> usize {
        match self.diagonal {
            Diagonal::Gaps(_) => m,
            Diagonal::Open { .. } => 2 * m,
        }
    }

    /// [`OrbitalHessian::apply`] in the open or the external mode: each
    /// column's two left factors, one J/K call over the `2 m`, then each
    /// column's blocks.
    pub(super) fn apply_open<F>(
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
        let Diagonal::Open {
            beta: c,
            c_sv,
            fock: (fa, fb),
            external,
        } = self.diagonal
        else {
            unreachable!("apply hands the open modes alone here");
        };
        let (n, a) = (self.n, self.o);
        let (s, v, u) = (a - c, n - a, n - c);
        let (na, size) = (n * a, self.order());
        let [ni, ai, ci, si, vi, ui] = blas_dims([n, a, c, s, v, u])?;
        let c_c = part(&self.c_o, 0, n * c);
        // A column's x^β, x^α's closed columns (x^β's rows from s on), κ_at,
        // and their leading dimension; externally x^α's closed and open
        // columns, one block after the other, then x^β.
        let (b_at, ld, closed_len) = if external {
            (v * a, vi, v * c)
        } else {
            (0, ui, u * c - s)
        };
        let x = |col: usize| {
            let at = col * size;
            let (closed, open) = if external {
                (at, at + v * c)
            } else {
                (at + s, at + u * c)
            };
            (
                part(input, at + b_at, u * c),
                part(input, closed, closed_len),
                part(input, open, v * s),
            )
        };
        let pass = OpenPass { c, c_sv, ld };
        self.open_left_factors(held, left, &pass, x, m)?;
        self.two_electron(held, jk, (&*left, 2 * m), sums)?;
        let gpu = held.gpu(GPU0);
        for col in 0..m {
            let (xb, xa_c, xvo) = x(col);
            let (g_a, g_b) = (&sums[2 * col], &sums[2 * col + 1]);
            let to = &mut part_mut(half, 2 * col * na, na);
            gpu.gemm(
                OP_N, OP_N, ni, ai, ni, 1.0, g_a, ni, &self.c_o, ni, 0.0, to, ni,
            )?;
            let to = &mut part_mut(half, (2 * col + 1) * na, n * c);
            gpu.gemm(OP_N, OP_N, ni, ci, ni, 1.0, g_b, ni, &c_c, ni, 0.0, to, ni)?;
            let h_a = part(&*half, 2 * col * na, na);
            let h_b = part(&*half, (2 * col + 1) * na, n * c);
            let mut out = part_mut(output, col * size, size);
            // Beta's block: C_svᵀ G_β C_c + F^β_vv x^β − x^β F^β_cc.
            let to = &mut part_mut(&mut out, b_at, u * c);
            gpu.gemm(
                OP_T, OP_N, ui, ci, ni, 1.0, &c_sv, ni, &h_b, ni, 0.0, to, ui,
            )?;
            let fb_vv = tail(&fb, c + n * c);
            gpu.gemm(
                OP_N, OP_N, ui, ci, ui, 1.0, &fb_vv, ni, &xb, ui, 1.0, to, ui,
            )?;
            gpu.gemm(OP_N, OP_N, ui, ci, ci, -1.0, &xb, ui, &fb, ni, 1.0, to, ui)?;
            // Alpha's closed columns, added to beta's rows from s on, or
            // externally their own block:
            // C_vᵀ G_α C_c + F^α_vv x^α_c − x^α_c F^α_cc − κ_at F^α_sc.
            let fa_vv = tail(&fa, a + n * a);
            let (closed, keep, open) = if external {
                (0, 0.0, v * c)
            } else {
                (s, 1.0, u * c)
            };
            let to = &mut part_mut(&mut out, closed, closed_len);
            gpu.gemm(
                OP_T, OP_N, vi, ci, ni, 1.0, &self.c_v, ni, &h_a, ni, keep, to, ld,
            )?;
            gpu.gemm(
                OP_N, OP_N, vi, ci, vi, 1.0, &fa_vv, ni, &xa_c, ld, 1.0, to, ld,
            )?;
            gpu.gemm(
                OP_N, OP_N, vi, ci, ci, -1.0, &xa_c, ld, &fa, ni, 1.0, to, ld,
            )?;
            let fa_sc = tail(&fa, c);
            gpu.gemm(
                OP_N, OP_N, vi, ci, si, -1.0, &xvo, vi, &fa_sc, ni, 1.0, to, ld,
            )?;
            // Alpha's open columns, κ_at's block:
            // C_vᵀ G_α C_s + F^α_vv κ_at − x^α_c F^α_cs − κ_at F^α_ss.
            let to = &mut part_mut(&mut out, open, v * s);
            let h_s = tail(&h_a, n * c);
            gpu.gemm(
                OP_T, OP_N, vi, si, ni, 1.0, &self.c_v, ni, &h_s, ni, 0.0, to, vi,
            )?;
            gpu.gemm(
                OP_N, OP_N, vi, si, vi, 1.0, &fa_vv, ni, &xvo, vi, 1.0, to, vi,
            )?;
            let fa_cs = tail(&fa, n * c);
            gpu.gemm(
                OP_N, OP_N, vi, si, ci, -1.0, &xa_c, ld, &fa_cs, ni, 1.0, to, vi,
            )?;
            let fa_ss = tail(&fa, c + n * c);
            gpu.gemm(
                OP_N, OP_N, vi, si, si, -1.0, &xvo, vi, &fa_ss, ni, 1.0, to, vi,
            )?;
        }
        Ok(())
    }

    /// Each column's two left factors of an open-mode pass of `m` columns
    /// into `left`: `L_α = C_v x^α`, then `L_β = C_sv x^β` with zero columns
    /// on the open ones.
    ///
    /// `x` gives a column's x^β, x^α's closed columns and κ_at.
    fn open_left_factors<'b>(
        &self,
        held: &mut Held<'_>,
        left: &mut DeviceScratch<'_, f64>,
        pass: &OpenPass<'_>,
        x: impl Fn(usize) -> (Part<'b, f64>, Part<'b, f64>, Part<'b, f64>),
        m: usize,
    ) -> Status {
        let (n, a, c, ld) = (self.n, self.o, pass.c, pass.ld);
        let (s, v, u) = (a - c, n - a, n - c);
        let na = n * a;
        let [ni, ci, si, vi, ui] = blas_dims([n, c, s, v, u])?;
        for col in 0..m {
            let (xb, xa_c, xvo) = x(col);
            let gpu = held.gpu(GPU0);
            let mut la = part_mut(left, 2 * col * na, na);
            let to = &mut part_mut(&mut la, 0, n * c);
            gpu.gemm(
                OP_N, OP_N, ni, ci, vi, 1.0, &self.c_v, ni, &xa_c, ld, 0.0, to, ni,
            )?;
            let to = &mut part_mut(&mut la, n * c, n * s);
            gpu.gemm(
                OP_N, OP_N, ni, si, vi, 1.0, &self.c_v, ni, &xvo, vi, 0.0, to, ni,
            )?;
            let mut lb = part_mut(left, (2 * col + 1) * na, na);
            let to = &mut part_mut(&mut lb, 0, n * c);
            gpu.gemm(
                OP_N, OP_N, ni, ci, ui, 1.0, &pass.c_sv, ni, &xb, ui, 0.0, to, ni,
            )?;
            gpu.stream().zero(&mut part_mut(&mut lb, n * c, n * s))?;
        }
        Ok(())
    }
}

/// What an open-mode pass reads of its operator beside C_o and C_v.
struct OpenPass<'p> {
    /// The doubly occupied orbitals.
    c: usize,
    /// C's last `n − n_beta` columns.
    c_sv: Part<'p, f64>,
    /// The leading dimension of x^α's closed columns in a rotation.
    ld: i32,
}
