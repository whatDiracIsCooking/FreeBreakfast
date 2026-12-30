//! Forms EOM-CCSD's one-particle transition densities (`docs/eom_ccsd.md`,
//! "The transition densities").
//!
//! They are `D^{0k}` from a right vector with the ground state's λ, and its
//! r0, and `D^{k0}` from a left vector, each over every orbital and
//! undressed, on gpu0 ([`TransitionPhase`]); r0's two integrals, `(ia|jb)`
//! and F̃_ov, from the MO store's `(ai|Q)`
//! ([`ground`](TransitionPhase::ground)); and the dipole moments of a density
//! ([`moments`](TransitionPhase::moments)). Amplitude-sized contractions but
//! `(ia|jb)`'s one gemm; written from the safe wrappers alone: the gemm, the
//! contraction and the permute-add.

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, OP_N, OP_T, Part, PartMut,
    Ring, blas_extent, part, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use crate::ccsd::Vector;
use crate::ccsd::residual::scratch;

/// The two integrals r0 reads, at the amplitudes.
#[derive(Clone, Copy)]
pub struct Integrals<G, F = G> {
    /// The undressed `(ia|jb)` at `[i, j, a, b]`.
    pub g: G,
    /// F̃'s active–virtual block, `F̃_kc` at `c + v k`.
    pub f_ov: F,
}

/// A root's operands, each on the phase's GPU in the residual phase's
/// layouts: singles `o × v` (`x_ia` at `a + v i`), doubles `[i, j, a, b]`.
#[derive(Clone, Copy)]
pub struct Root<'a> {
    /// The root's ω.
    pub omega: f64,
    /// The amplitudes.
    pub t: Vector<Part<'a, f64>>,
    /// The ground state's multipliers.
    pub l: Vector<Part<'a, f64>>,
    /// The root's right vector.
    pub r: Vector<Part<'a, f64>>,
    /// The two integrals r0 reads.
    pub integrals: Integrals<Part<'a, f64>>,
}

/// A root's two results on the phase's GPU.
pub struct Results<'a, D, R> {
    /// `D^{0k}`, `n_mo × n_mo` row-major.
    pub d: &'a mut D,
    /// r0, one double.
    pub r0: &'a mut R,
}

/// EOM-CCSD's one-particle transition densities of one root on gpu0, over
/// `n_frz` frozen and `n_act` active occupied orbitals and `n_vir`
/// virtuals.
///
/// With `docs/eom_ccsd.md`'s conventions (orbitals frozen, active
/// occupied, virtual; t the converged amplitudes, λ the ground state's Λ,
/// O the occupied projector, x the singles matrix of R1, `x_ai = R_i^a`),
/// and `𝒰(X) = (1 − t)ᵀ X (1 + t)ᵀ` the undressing:
///
/// ```text
/// F̄(λ; τ):  F̄_ai = λ_ia      F̄_kc = Σ_ia λ_ia (2 τ − τᵀ)_ik^ac
///           F̄_bc = 2 Σ_ija λ_ij^ab τ_ij^ac      F̄_kj = −2 Σ_iab λ_ij^ab τ_ik^ab
/// F̄₂(λ; τ): F̄(λ; τ) without its ai block          D̃ = F̄(λ; t2) + 2 O
///
/// r0      = (2 Σ_kc F̃_kc R_k^c + Σ_ijab (ia|jb) u(R)_ij^ab) / ω
/// c_ia    = 2 Σ_jb λ_ij^ab R_j^b
/// D^{0k}  = 𝒰( r0 D̃ + F̄₂(λ; R2) + [D̃, xᵀ] + (λ·R) 2 O + F̄(c, 0; t2) )
/// D^{k0}  = 𝒰( F̄(L; t2) )
/// ```
///
/// [`d0k`](TransitionPhase::d0k) forms r0 and `D^{0k}`,
/// [`dk0`](TransitionPhase::dk0) `D^{k0}`, each `n_mo × n_mo` row-major
/// over every orbital: a frozen orbital's rows and columns zero but the
/// reference's diagonal. `2 O` is never formed: its part of `[D̃, xᵀ]` is
/// `2 R1` in the active–virtual block, and `(r0 + λ·R) 2 O` is added on
/// the occupied diagonal from a device scalar, so nothing is read back
/// between the two. `tr 𝒰(X) = tr X`, so `tr D^{k0} = 0` and `tr D^{0k} =
/// 2 n_occ (r0 + λ·R)`, zero for a left vector orthogonal to the reference
/// and its biorthogonal right one (`docs/eom_ccsd.md`, "The transition
/// densities").
///
/// The phase is gpu0's alone: the operands are amplitude-sized, `o v`,
/// `o² v²` and `n_mo²`, and the sums' order is the contraction's on one
/// GPU, so the result does not depend on the GPU count.
///
/// ```
/// use fb_cc::eom::transition::TransitionPhase;
///
/// // One frozen and four active occupied orbitals, 19 virtuals.
/// let phase = TransitionPhase::new(1, 4, 19);
/// // Three n_mo × n_mo work matrices, c, a scalar and the occupied ones,
/// // and the contractions' scratch.
/// assert!(phase.device_len() >= 3 * 24 * 24 + 4 * 19 + 1 + 5);
/// assert_eq!(phase.staging_len(), 5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransitionPhase {
    n_frz: usize,
    n_act: usize,
    n_vir: usize,
}

/// A run of orbitals: rows or columns of an `n_mo × n_mo` matrix.
#[derive(Clone, Copy)]
struct Orbitals {
    /// The first orbital.
    first: usize,
    /// How many.
    count: usize,
}

/// λ1 as [`fbar`](TransitionPhase::fbar) takes it.
struct Singles<'a, 'p> {
    /// λ1, `o × v`.
    l1: &'a Part<'p, f64>,
    /// Whether F̄'s ai block is wanted beside its kc block.
    ai: bool,
}

/// A contraction: its spec, its two operands' blocks and its target's, as
/// [`contract`] takes them.
type Spec = (&'static str, Block, Block, Block);

/// The phase's contractions, each by its use.
struct Specs {
    /// `Σ_kc x_kc y_kc`, two `o × v` operands into a scalar.
    dot1: Spec,
    /// `Σ_ijab x_ij^ab y_ij^ab`, and with y's virtual pair exchanged.
    dot2: Spec,
    dot2_swapped: Spec,
    /// `s X`, a scalar times an `n_mo × n_mo` matrix.
    scale: Spec,
    /// `2 s` added on the occupied diagonal, from the occupied ones.
    diagonal: Spec,
    /// `c_ia = Σ_jb λ_ij^ab R_j^b`.
    c: Spec,
    /// F̄'s kc block, over τ and over τ with its virtual pair exchanged.
    fbar_kc: Spec,
    fbar_kc_swapped: Spec,
    /// F̄'s bc and kj blocks.
    fbar_bc: Spec,
    fbar_kj: Spec,
    /// `(X y)_pa = Σ_i X_pi y_ia` into the virtual columns, y `o × v`.
    right_by: Spec,
    /// `(y X)_iq = Σ_a y_ia X_aq` into the active rows.
    left_by: Spec,
    /// F̃_kc's terms, `Σ_ld (kc|ld) t_ld` and with the virtual pair
    /// exchanged.
    f_ov: Spec,
    f_ov_swapped: Spec,
    /// `M_x = Σ_pq D_pq r_x,pq`, three `n_mo × n_mo` matrices.
    moments: Spec,
}

impl TransitionPhase {
    /// The phase over `n_frz` frozen and `n_act` active occupied orbitals
    /// and `n_vir` virtuals.
    #[debug_requires(
        lt!(0, n_act) && lt!(0, n_vir),
        "an active occupied orbital and a virtual"
    )]
    #[must_use]
    pub fn new(n_frz: usize, n_act: usize, n_vir: usize) -> Self {
        Self {
            n_frz,
            n_act,
            n_vir,
        }
    }

    /// The device scratch [`d0k`](TransitionPhase::d0k),
    /// [`dk0`](TransitionPhase::dk0) and
    /// [`moments`](TransitionPhase::moments) take, in doubles: three
    /// `n_mo²` matrices, c (`o v`), a scalar, the occupied ones and the
    /// contractions' scratch.
    #[must_use]
    pub fn device_len(&self) -> usize {
        let n = self.n_mo();
        let s = self.specs();
        let most = scratch(&[
            s.dot1,
            s.dot2,
            s.dot2_swapped,
            s.scale,
            s.diagonal,
            s.c,
            s.fbar_kc,
            s.fbar_kc_swapped,
            s.fbar_bc,
            s.fbar_kj,
            s.right_by,
            s.left_by,
            s.moments,
        ]);
        (3 * n * n + self.n_act * self.n_vir + 1 + self.n_occ()).saturating_add(most)
    }

    /// The pinned staging [`d0k`](TransitionPhase::d0k) takes, in doubles:
    /// the occupied diagonal's ones, `n_occ`.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.n_occ()
    }

    /// The orbitals.
    fn n_mo(&self) -> usize {
        self.n_frz + self.n_act + self.n_vir
    }

    /// The occupied orbitals.
    fn n_occ(&self) -> usize {
        self.n_frz + self.n_act
    }

    /// The active occupied orbitals.
    fn act(&self) -> Orbitals {
        Orbitals {
            first: self.n_frz,
            count: self.n_act,
        }
    }

    /// The virtuals.
    fn vir(&self) -> Orbitals {
        Orbitals {
            first: self.n_occ(),
            count: self.n_vir,
        }
    }

    /// The `n_mo × n_mo` block of the rows `rows` and the columns `columns`.
    fn square(&self, rows: Orbitals, columns: Orbitals) -> Block {
        let n = self.n_mo();
        Block::of(
            &[n, n],
            &[rows.first, columns.first],
            &[rows.count, columns.count],
        )
    }

    fn specs(&self) -> Specs {
        let (n, no, o, v) = (self.n_mo(), self.n_occ(), self.n_act, self.n_vir);
        let (act, vir) = (self.act(), self.vir());
        let all = Orbitals { first: 0, count: n };
        let s = |r, c| self.square(r, c);
        let (ov, oovv, one) = (
            Block::whole(&[o, v]),
            Block::whole(&[o, o, v, v]),
            Block::whole(&[]),
        );
        let swapped = oovv.permuted(&[0, 1, 3, 2]);
        // The occupied diagonal: column 0 of the matrix read as rows of
        // n_mo + 1.
        let diagonal = Block::of(&[no, n + 1], &[0, 0], &[no, 1]);
        Specs {
            dot1: ("kc,kc->", ov, ov, one),
            dot2: ("ijab,ijab->", oovv, oovv, one),
            dot2_swapped: ("ijab,ijab->", oovv, swapped, one),
            scale: ("pq,->pq", Block::whole(&[n, n]), one, Block::whole(&[n, n])),
            diagonal: ("kz,->kz", Block::whole(&[no, 1]), one, diagonal),
            c: ("ijab,jb->ia", oovv, ov, ov),
            fbar_kc: ("ia,ikac->kc", ov, oovv, s(act, vir)),
            fbar_kc_swapped: ("ia,ikac->kc", ov, swapped, s(act, vir)),
            fbar_bc: ("ijab,ijac->bc", oovv, oovv, s(vir, vir)),
            fbar_kj: ("ijab,ikab->kj", oovv, oovv, s(act, act)),
            right_by: ("pi,ia->pa", s(all, act), ov, s(all, vir)),
            left_by: ("ia,aq->iq", ov, s(vir, all), s(act, all)),
            f_ov: ("klcd,ld->kc", oovv, ov, ov),
            f_ov_swapped: ("klcd,ld->kc", swapped, ov, ov),
            moments: (
                "pq,xpq->x",
                Block::whole(&[n, n]),
                Block::whole(&[3, n, n]),
                Block::whole(&[3]),
            ),
        }
    }

    /// The device scratch [`ground`](TransitionPhase::ground) takes, in
    /// doubles: the gemm's `o v × o v` and the contractions' scratch.
    #[must_use]
    pub fn ground_len(&self) -> usize {
        let s = self.specs();
        let ov = self.n_act * self.n_vir;
        (ov * ov).saturating_add(scratch(&[s.f_ov, s.f_ov_swapped]))
    }

    /// The two integrals r0 reads ([`d0k`](TransitionPhase::d0k)) into
    /// `to`, on `gpu`'s stream, enqueue-only: `to.g`, the undressed
    /// `(ia|jb)` at `[i, j, a, b]`, from `b_vo`, the MO store's `(ai|Q)` (`n_aux` rows of
    /// `n_vir n_occ` at `a + n_vir i`, i over every occupied orbital), by
    /// one gemm over its active columns; and `to.f_ov`, F̃'s active–virtual
    /// block at `c + v k` at the amplitudes' `t1`:
    ///
    /// ```text
    /// F̃_kc = Σ_ld t_ld (2 (kc|ld) − (kd|lc))
    /// ```
    ///
    /// The dressing leaves an occupied–virtual block as it is, so F̃_kc is
    /// `G̃_kc − G_kc`, the Fock build's change from B to B̃, whose only
    /// dressed blocks there are `B̃_oo = B_oo + B_ov t` and J̃'s, linear in
    /// t1 (`docs/eom_ccsd.md`, "The transition densities").
    ///
    /// # Errors
    /// `Unsupported` past the gemm's 32-bit extents; the gemm's, a
    /// permute's or a contraction's failure.
    #[debug_requires(
        eq!(b_vo.len(), n_aux * self.n_vir * self.n_occ())
            && eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(to.f_ov.len(), t1.len())
            && eq!(to.g.len(), t1.len() * t1.len())
            && le!(self.ground_len(), scratch.len()),
        "the store's (ai|Q), t1 and F̃_ov o × v, (ia|jb) o × o × v × v, the scratch the phase's"
    )]
    pub fn ground(
        &self,
        gpu: &GpuResources,
        n_aux: usize,
        b_vo: &impl DeviceSlice<f64>,
        t1: &impl DeviceSlice<f64>,
        to: Integrals<&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Integrals { g, f_ov } = to;
        let (o, v, row) = (self.n_act, self.n_vir, self.n_vir * self.n_occ());
        let ov = o * v;
        let extent = |x| blas_extent("the transition densities' (ia|jb): an extent", x);
        let (ovi, qi, rowi) = (extent(ov)?, extent(n_aux)?, extent(row)?);
        let sp = self.specs();
        let (mut iajb, mut cs) = split_at_mut(scratch, ov * ov);
        // The active columns of (ai|Q) read as an o v × n_aux matrix of
        // leading dimension n_vir n_occ; (ia|jb) = B_ovᵀ B_ov, symmetric,
        // laid out [i, a, j, b], then permuted to [i, j, a, b].
        let active = part(b_vo, self.n_frz * v, b_vo.len() - self.n_frz * v);
        gpu.gemm(
            OP_N, OP_T, ovi, ovi, qi, 1.0, &active, rowi, &active, rowi, 0.0, &mut iajb, ovi,
        )?;
        let laid = Block::whole(&[o, v, o, v]).permuted(&[0, 2, 1, 3]);
        let whole = Block::whole(&[o, o, v, v]);
        permute(gpu, 1.0, (&iajb, &laid), 0.0, (&mut *g, &whole))?;
        for (alpha, beta, (s, ba, bb, bo)) in [(2.0, 0.0, sp.f_ov), (-1.0, 1.0, sp.f_ov_swapped)] {
            contract(
                gpu,
                alpha,
                s,
                (&*g, &ba),
                (t1, &bb),
                beta,
                (&mut *f_ov, &bo),
                &mut cs,
            )?;
        }
        Ok(())
    }

    /// The dipole moments of the density `d` (`n_mo × n_mo` row-major),
    /// `out_x = −Σ_pq D_pq r_x,pq`, the electrons' charge on `r`, the
    /// three dipole matrices `r` in the orbitals (`3 × n_mo × n_mo`, each
    /// symmetric), into `out`'s three doubles on `gpu`'s stream.
    /// Enqueue-only.
    ///
    /// # Errors
    /// The contraction's failure.
    #[debug_requires(
        eq!(d.len(), self.n_mo() * self.n_mo())
            && eq!(r.len(), 3 * d.len())
            && eq!(out.len(), 3)
            && le!(self.device_len(), scratch.len()),
        "D is n_mo × n_mo, r three of them, out three doubles, the scratch the phase's"
    )]
    pub fn moments(
        &self,
        gpu: &GpuResources,
        r: &impl DeviceSlice<f64>,
        d: &impl DeviceSlice<f64>,
        out: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (s, ba, bb, bo) = self.specs().moments;
        contract(gpu, -1.0, s, (d, &ba), (r, &bb), 0.0, (out, &bo), scratch)
    }

    /// r0 and `D^{0k}` of `root`, on `gpu`'s stream, into `to`. The occupied diagonal's ones go
    /// up through `staging`, a ring of one on `ring`, which comes back
    /// once that copy has run; nothing comes down.
    ///
    /// # Errors
    /// A contraction's, a permute's or the copy's failure.
    #[debug_requires(
        eq!(root.t.singles.len(), self.n_act * self.n_vir)
            && eq!(root.l.singles.len(), root.t.singles.len())
            && eq!(root.r.singles.len(), root.t.singles.len())
            && eq!(root.integrals.f_ov.len(), root.t.singles.len()),
        "the singles and F̃_ov are o × v"
    )]
    #[debug_requires(
        eq!(root.t.doubles.len(), root.t.singles.len() * root.t.singles.len())
            && eq!(root.l.doubles.len(), root.t.doubles.len())
            && eq!(root.r.doubles.len(), root.t.doubles.len())
            && eq!(root.integrals.g.len(), root.t.doubles.len()),
        "the doubles and (ia|jb) are o × o × v × v"
    )]
    #[debug_requires(
        eq!(to.d.len(), self.n_mo() * self.n_mo())
            && eq!(to.r0.len(), 1)
            && le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), staging.len()),
        "D is n_mo × n_mo, r0 one double, the scratch and staging the phase's"
    )]
    pub fn d0k<S: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        mut staging: S,
        root: &Root<'_>,
        to: Results<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<S> {
        let omega = root.omega;
        let (t1, t2) = (&root.t.singles, &root.t.doubles);
        let (l1, l2) = (&root.l.singles, &root.l.doubles);
        let (r1, r2) = (&root.r.singles, &root.r.doubles);
        let (f_ov, g) = (&root.integrals.f_ov, &root.integrals.g);
        let Results { d, r0 } = to;
        let (n, no, ov) = (self.n_mo(), self.n_occ(), self.n_act * self.n_vir);
        let sp = self.specs();
        let (mut fb, mut rest) = split_at_mut(scratch, n * n);
        let (mut x, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut w, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut cv, mut rest) = split_at_mut(&mut rest, ov);
        let (mut s, mut rest) = split_at_mut(&mut rest, 1);
        let (mut ones, mut cs) = split_at_mut(&mut rest, no);
        macro_rules! c {
            ($alpha:expr, $spec:expr, $a:expr, $b:expr, $beta:expr, $out:expr) => {
                contract(
                    gpu,
                    $alpha,
                    $spec.0,
                    ($a, &$spec.1),
                    ($b, &$spec.2),
                    $beta,
                    ($out, &$spec.3),
                    &mut cs,
                )?
            };
        }
        let one = Block::whole(&[]);
        // The occupied diagonal's ones, up behind whatever last read the scratch.
        staging[..no].fill(1.0);
        let up = Ring::upload(gpu.stream(), ring, staging, &mut ones, true)?;
        // r0 = η·R / ω, u(R) as R2 and R2 with its virtual pair exchanged.
        c!(2.0 / omega, sp.dot1, f_ov, r1, 0.0, &mut *r0);
        c!(2.0 / omega, sp.dot2, g, r2, 1.0, &mut *r0);
        c!(-1.0 / omega, sp.dot2_swapped, g, r2, 1.0, &mut *r0);
        // s = r0 + λ·R, the reference's coefficient.
        permute(gpu, 1.0, (&*r0, &one), 0.0, (&mut s, &one))?;
        c!(1.0, sp.dot1, l1, r1, 1.0, &mut s);
        c!(1.0, sp.dot2, l2, r2, 1.0, &mut s);
        // F̄(λ; t2), the ground state's D̃ but its 2 O.
        let (l1, l2, t2) = (part(l1, 0, ov), part(l2, 0, ov * ov), part(t2, 0, ov * ov));
        gpu.stream().zero(&mut fb)?;
        let lam = |ai| Some(Singles { l1: &l1, ai });
        self.fbar(gpu, lam(true), Some(&l2), &t2, &mut fb, &mut cs)?;
        // r0 F̄ + F̄₂(λ; R2) + [F̄, xᵀ] + 2 R1 + s 2 O.
        gpu.stream().zero(&mut x)?;
        c!(1.0, sp.scale, &fb, &*r0, 1.0, &mut x);
        let r2 = part(r2, 0, ov * ov);
        self.fbar(gpu, lam(false), Some(&l2), &r2, &mut x, &mut cs)?;
        c!(1.0, sp.right_by, &fb, r1, 1.0, &mut x);
        c!(-1.0, sp.left_by, r1, &fb, 1.0, &mut x);
        let (act, vir) = (self.act(), self.vir());
        let ov_block = Block::whole(&[self.n_act, self.n_vir]);
        permute(
            gpu,
            2.0,
            (r1, &ov_block),
            1.0,
            (&mut x, &self.square(act, vir)),
        )?;
        c!(2.0, sp.diagonal, &ones, &s, 1.0, &mut x);
        // F̄(c, 0; t2), its ai and kc blocks.
        c!(2.0, sp.c, &l2, r1, 0.0, &mut cv);
        let cv = part(&cv, 0, ov);
        let from_c = Singles { l1: &cv, ai: true };
        self.fbar(gpu, Some(from_c), None, &t2, &mut x, &mut cs)?;
        self.undress(gpu, t1, &x, &mut w, d, &mut cs)?;
        up.home()
    }

    /// `D^{k0}` of the left vector `l`, on `gpu`'s stream, into `d`,
    /// `n_mo × n_mo` row-major: `𝒰(F̄(L; t2))`, with no reference part.
    /// The amplitudes `t` and L in [`Root`]'s layouts, on this GPU.
    /// Enqueue-only.
    ///
    /// # Errors
    /// A contraction's or a permute's failure.
    #[debug_requires(
        eq!(t.singles.len(), self.n_act * self.n_vir)
            && eq!(l.singles.len(), t.singles.len())
            && eq!(t.doubles.len(), t.singles.len() * t.singles.len())
            && eq!(l.doubles.len(), t.doubles.len()),
        "the singles are o × v and the doubles o × o × v × v"
    )]
    #[debug_requires(
        eq!(d.len(), self.n_mo() * self.n_mo()) && le!(self.device_len(), scratch.len()),
        "D is n_mo × n_mo, the scratch the phase's"
    )]
    pub fn dk0(
        &self,
        gpu: &GpuResources,
        t: Vector<Part<'_, f64>>,
        l: Vector<Part<'_, f64>>,
        d: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (t1, t2) = (&t.singles, &t.doubles);
        let (l1, l2) = (&l.singles, &l.doubles);
        let (n, ov) = (self.n_mo(), self.n_act * self.n_vir);
        let (_, mut rest) = split_at_mut(scratch, n * n);
        let (mut x, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut w, mut rest) = split_at_mut(&mut rest, n * n);
        let (_, mut cs) = split_at_mut(&mut rest, ov + 1 + self.n_occ());
        let (l1, l2, t2) = (part(l1, 0, ov), part(l2, 0, ov * ov), part(t2, 0, ov * ov));
        gpu.stream().zero(&mut x)?;
        let lam = Singles { l1: &l1, ai: true };
        self.fbar(gpu, Some(lam), Some(&l2), &t2, &mut x, &mut cs)?;
        self.undress(gpu, t1, &x, &mut w, d, &mut cs)
    }

    /// `F̄(λ; τ)`'s blocks added into `out`, `n_mo × n_mo`: with `singles`
    /// λ1, the kc block and, where wanted, the ai block; with `doubles`
    /// λ2, the bc and kj blocks.
    fn fbar(
        &self,
        gpu: &GpuResources,
        singles: Option<Singles<'_, '_>>,
        doubles: Option<&Part<'_, f64>>,
        tau: &Part<'_, f64>,
        out: &mut PartMut<'_, f64>,
        cs: &mut PartMut<'_, f64>,
    ) -> Status {
        let sp = self.specs();
        let (act, vir) = (self.act(), self.vir());
        let run = |alpha: f64,
                   spec: Spec,
                   a: &Part<'_, f64>,
                   out: &mut PartMut<'_, f64>,
                   cs: &mut PartMut<'_, f64>| {
            let (s, ba, bb, bo) = spec;
            contract(gpu, alpha, s, (a, &ba), (tau, &bb), 1.0, (out, &bo), cs)
        };
        if let Some(Singles { l1, ai }) = singles {
            if ai {
                let ov = Block::whole(&[self.n_act, self.n_vir]).permuted(&[1, 0]);
                permute(
                    gpu,
                    1.0,
                    (l1, &ov),
                    1.0,
                    (&mut *out, &self.square(vir, act)),
                )?;
            }
            run(2.0, sp.fbar_kc, l1, out, &mut *cs)?;
            run(-1.0, sp.fbar_kc_swapped, l1, out, &mut *cs)?;
        }
        if let Some(l2) = doubles {
            run(2.0, sp.fbar_bc, l2, out, &mut *cs)?;
            run(-2.0, sp.fbar_kj, l2, out, cs)?;
        }
        Ok(())
    }

    /// `d = 𝒰(x) = (1 − T) (x + x T)`, `T_ia = t_ia` the only block of
    /// `tᵀ`, through `w`.
    fn undress(
        &self,
        gpu: &GpuResources,
        t1: &impl DeviceSlice<f64>,
        x: &PartMut<'_, f64>,
        w: &mut PartMut<'_, f64>,
        d: &mut impl DeviceSliceMut<f64>,
        cs: &mut PartMut<'_, f64>,
    ) -> Status {
        let sp = self.specs();
        let nn = Block::whole(&[self.n_mo(), self.n_mo()]);
        permute(gpu, 1.0, (x, &nn), 0.0, (&mut *w, &nn))?;
        let (s, ba, bb, bo) = sp.right_by;
        contract(
            gpu,
            1.0,
            s,
            (x, &ba),
            (t1, &bb),
            1.0,
            (&mut *w, &bo),
            &mut *cs,
        )?;
        permute(gpu, 1.0, (&*w, &nn), 0.0, (&mut *d, &nn))?;
        let (s, ba, bb, bo) = sp.left_by;
        contract(gpu, -1.0, s, (t1, &ba), (&*w, &bb), 1.0, (d, &bo), cs)
    }
}
