//! Computes the fully internally contracted DF-CASPT2 energy over the
//! orbitals and roots of a CASSCF or a CASCI.
//!
//! It is density fitted over the SCF's `EriManager` and its aux set, on
//! gpu0 (`docs/caspt2.md`), `docs/caspt2/caspt2.tex` its derivation. No
//! `cpp-final` module is ported.
//!
//! - **The Fock** ([`fock`]): the generalized Fock of a state's γ or of an
//!   average's Σ_I w_I γ_I from `(h, B, γ)` in the MO basis, the core and
//!   the virtuals then made canonical over it ([`canonicalize`]), its
//!   blocks read through [`Space::block`], and E0 ([`Canonical::e0`]).
//! - **F̂′** ([`block_diagonal`]): over a RAS reference, f_tu zeroed
//!   between the RAS subspaces.
//! - **A state's inputs** ([`Inputs`]): everything a class reads, the
//!   MO blocks of B as `crate::integrals` lays them out, the canonical
//!   Fock and its energies, F^I, the RDMs and dm4f, and a RAS
//!   reference's spec.
//! - **The classes** ([`classes`]): the eight, each one's metric and Fock
//!   block and its uncoupled energy, and the paired classes' ± coordinates
//!   beside PC's per-tuple ones; [`classes_adjoint`] the paired backwards.
//! - **The couplings through f_ia** ([`sigma_ia`]): Si–Sijr, Sr–Srsi
//!   and Sir–Sijrs, each block on one class's amplitudes into the
//!   other's σ.
//! - **The shifts** ([`Shift`]): the real or imaginary shift of the
//!   classes' denominators and its correction, the uncoupled classes'
//!   through [`classes::shifted_class_energy`].
//! - **IPEA** ([`ipea`]): the IPEA terms of each class's A, on each ±
//!   block's diagonal.
//! - **The couplings through f_ta** ([`sigma_ta`]): the active–virtual
//!   Fock block's action between the classes a virtual apart, each way,
//!   in the classes' bases, and its adjoint ([`sigma_ta_adjoint`]).
//! - **The coupled solve** ([`solve`], [`solve_scratch`]): PCG over
//!   every class's amplitudes in their orthonormal coordinates, the three
//!   coupling families both ways, E_shift and E2 by the Hylleraas
//!   functional; [`multipliers`] solves it at a caller's right-hand side.
//! - **The state-specific result** ([`state`]): every root of a
//!   reference through the stages above, the body of `[caspt2]`.
//! - **XMS's model space** ([`model_dm1`], [`average_dm1`],
//!   [`model_fock`], [`rotation`], [`rotate`]): the roots' transition
//!   dm1, the average density at the reference's weights, F_IJ over its
//!   Fock, the rotation U that diagonalizes it and the rotated roots.
//! - **XMS's H_eff** ([`couplings`], [`couplings_scratch`],
//!   [`effective_hamiltonian`]): each ordered rotated pair's
//!   C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ class by class from J̃'s amplitudes in J̃'s frame,
//!   and H_eff over the reference block Uᵀ R U, its eigenpairs over the
//!   rotated and the input roots.
//! - **XDW and RMS** ([`xdw`]): the dynamic weights ω over the rotated
//!   states, each state's density, Fock and canonical frame from them,
//!   and XMS's couplings and H_eff over those frames.
//! - **The multistate result** ([`multistate`]): XMS, XDW and RMS of a
//!   reference's roots together through the stages above, the body of
//!   `[caspt2] multistate`.
//!
//! # The Fock
//!
//! With `(pq|rs) = Σ_Q B_Q,pq B_Q,rs` and D the whole density over the
//! orbitals, 2 on the core's diagonal (the frozen core's included) and γ
//! over the active block,
//!
//! ```text
//! f_pq = h_pq + Σ_rs D_rs [(pq|rs) − ½ (ps|rq)]         = F^I + F^A(γ)
//! E0   = 2 Σ_i f_ii + Σ_tu f_tu γ_tu,  E0^act = Σ_tu f_tu γ_tu
//! ```
//!
//! (`docs/caspt2.md`, "Conventions and layouts"). B is `[p][q][Q]` over
//! every orbital, `crate::integrals`' Λ layout, `n_mo × n_mo × n_aux`;
//! h and f are `n_mo × n_mo`, symmetric. The Coulomb term is two gemvs
//! over B through the Coulomb density `d_Q = Σ_rs D_rs B_Q,rs`; the
//! exchange is walked over a batch of f's rows at a time, `Y_p = B_p D`
//! over the occupied orbitals by one strided-batched gemm and the rows'
//! `Yᵀ B` by one gemm, so no `n_mo n_occ n_aux` intermediate need exist.
//!
//! **The core and the virtuals are canonical over the Fock that defines
//! H0** (`docs/caspt2.md`, "The zeroth-order Hamiltonian"):
//! [`canonicalize`] takes the caller's f and C through
//! [`fb_mcscf::canonical::canonicalize`], the whole core at once, and leaves
//! `Rᵀ f R`. The active orbitals are not rotated, so γ, the RDMs and E0
//! stay.
//!
//! **Over a RAS reference the active block is F̂′'s** (`docs/caspt2.md`,
//! "The zeroth-order Hamiltonian"): [`block_diagonal`] zeroes f_tu for t
//! and u in different subspaces of the reference's [`ras::Spec`], after
//! the canonicalization, which F̂′ does not touch, and before anything
//! reads f_tu: E0, every class's A, the couplings and dm4f.
//!
//! **The frozen core is split by reader** (`docs/caspt2.md`, "Frozen
//! core"), as NEVPT2's: f, its canonicalization and E0 run over the whole
//! core, the frozen orbitals its lowest [`Space::frozen`], and the blocks
//! the classes read ([`Space::block`]) and the MO blocks start at the
//! first correlated core orbital.
//!
//! Safe Rust, as the rest of the crate: it launches no kernel of its own.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, Pending,
    blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mcscf::{canonical, ras};
use fb_recipes::einsum::Block;

use crate::integrals::{Counts, MoBlocks};

pub mod adjoint;
pub mod classes;
pub mod classes_adjoint;
pub mod ipea;
pub mod lagrangian;
pub mod multistate;
pub mod nac;
mod shift;
pub mod sigma_ia;
pub mod sigma_ia_adjoint;
pub mod sigma_it;
pub mod sigma_it_adjoint;
pub mod sigma_ta;
pub mod sigma_ta_adjoint;
mod solve;
pub mod state;
pub mod xdw;
mod xms;
pub mod xms_adjoint;

pub use shift::{Shift, ShiftPairs};
pub use solve::{
    CLASSES, Multipliers, Options, Solution, Solved, Span, multipliers, solve, solve_scratch,
};
pub use xms::{
    EffectiveHamiltonian, average_dm1, couplings, couplings_scratch, effective_hamiltonian,
    model_dm1, model_dm1_len, model_fock, rotate, rotation,
};

/// The orbital spaces: the correlated frame of the classes, and the
/// frozen core in front of it.
///
/// ```
/// use fb_mrpt::caspt2::Space;
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 1 };
/// assert_eq!((space.n_core(), space.n_mo()), (3, 12));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    /// The aux functions, the correlated core, the active and the virtual
    /// orbitals.
    pub counts: Counts,
    /// The frozen core orbitals, the lowest, before the correlated core.
    pub frozen: usize,
}

impl Space {
    /// The whole core, frozen and correlated.
    #[must_use]
    pub fn n_core(&self) -> usize {
        self.frozen + self.counts.core
    }

    /// Every orbital.
    #[must_use]
    pub fn n_mo(&self) -> usize {
        self.n_core() + self.counts.act + self.counts.virt
    }

    /// Where `which` lies in f, `n_mo × n_mo` row-major, its core the
    /// correlated core's: f_ij, f_tu, f_ab, f_it (`n_core × n_act`), f_ta
    /// (`n_act × n_virt`) and f_ia (`n_core × n_virt`), as `fb_recipes`'
    /// contractions take an operand.
    ///
    /// ```
    /// use fb_mrpt::caspt2::{FockBlock, Space};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 1 };
    /// let it = space.block(FockBlock::CoreActive);
    /// assert_eq!((it.dims(), it.offset()), (&[2, 3][..], 10 + 3));
    /// ```
    #[must_use]
    pub fn block(&self, which: FockBlock) -> Block {
        let (m, f, c) = (self.n_mo(), self.frozen, self.counts);
        let (core, act, virt) = ((f, c.core), (f + c.core, c.act), (m - c.virt, c.virt));
        let (rows, cols) = match which {
            FockBlock::Core => (core, core),
            FockBlock::Active => (act, act),
            FockBlock::Virtual => (virt, virt),
            FockBlock::CoreActive => (core, act),
            FockBlock::ActiveVirtual => (act, virt),
            FockBlock::CoreVirtual => (core, virt),
        };
        Block::of(&[m, m], &[rows.0, cols.0], &[rows.1, cols.1])
    }
}

/// A block of the Fock, the correlated core's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FockBlock {
    /// f_ij, diagonal once canonical.
    Core,
    /// f_tu, kept whole.
    Active,
    /// f_ab, diagonal once canonical.
    Virtual,
    /// f_it, the core–active coupling.
    CoreActive,
    /// f_ta, the active–virtual coupling.
    ActiveVirtual,
    /// f_ia, the core–virtual coupling: zero at a converged CASSCF over
    /// its own Fock.
    CoreVirtual,
}

/// Returns the device doubles of scratch [`fock`] takes at a batch of
/// `width` of f's rows (at least one).
///
/// They are the Coulomb density (`n_aux`), the density over the occupied
/// rows (`n_occ n_mo`) and the batch's `Y` (`width n_occ n_aux`), `n_occ`
/// the whole core and the active orbitals. The pinned doubles are
/// [`fock_host_len`]'s.
///
/// ```
/// use fb_mrpt::caspt2::{Space, fock_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 0 };
/// assert_eq!(fock_scratch(&space, 2) - fock_scratch(&space, 1), 5 * 10);
/// ```
#[must_use]
pub fn fock_scratch(space: &Space, width: usize) -> usize {
    let o = space.n_core() + space.counts.act;
    space.counts.aux + o * space.n_mo() + width.max(1) * o * space.counts.aux
}

/// The pinned doubles [`fock`] takes: the density over the occupied rows,
/// `n_occ n_mo`, going up.
#[must_use]
pub fn fock_host_len(space: &Space) -> usize {
    (space.n_core() + space.counts.act) * space.n_mo()
}

/// Builds the generalized Fock f of the active density `gamma` from `h`
/// and `b` into `f`, on `gpu`'s stream (the module's "The Fock").
///
/// `gamma` is `n_act²`, a state's γ or an average's, on the host; `h` is
/// `n_mo²`, `b` is B, `[p][q][Q]` over every orbital, and `f` is `n_mo²`.
/// The exchange runs in batches of f's rows, the widest `scratch` holds
/// ([`fock_scratch`]). The density goes up from `host`
/// ([`fock_host_len`]'s doubles), whose upload's [`Pending`] is returned
/// holding it; the rest is enqueue-only.
///
/// # Errors
/// An enqueue's failure.
#[debug_requires(eq!(gamma.len(), space.counts.act.pow(2)), "γ is n_act²")]
#[debug_requires(
    le!(space.n_mo().pow(2), h.len()) && le!(space.n_mo().pow(2), f.len())
        && le!(space.n_mo().pow(2) * space.counts.aux, b.len()),
    "h and f hold n_mo², B n_mo² n_aux"
)]
#[debug_requires(
    le!(fock_scratch(space, 1), scratch.len()) && le!(fock_host_len(space), host.len()),
    "the scratch holds a batch of one row, the host end the density"
)]
#[debug_requires(
    fits_i32!(space.n_mo().checked_mul(space.n_mo()))
        && fits_i32!(space.n_mo().checked_mul(space.counts.aux)),
    "every extent within the BLAS's i32"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the Fock's operands, each its own"
)]
pub fn fock<'g, H>(
    gpu: &'g GpuResources,
    space: &Space,
    h: &impl DeviceSlice<f64>,
    b: &impl DeviceSlice<f64>,
    gamma: &[f64],
    mut host: H,
    f: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'g, H>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (m, q, a, nc) = (
        space.n_mo(),
        space.counts.aux,
        space.counts.act,
        space.n_core(),
    );
    let o = nc + a;
    let on = gpu.stream();
    on.copy_device(&mut part_mut(f, 0, m * m), &part(h, 0, m * m))?;

    // D over the occupied rows, `[r][s]`, r < n_occ and s < n_mo.
    let d_host = &mut host[..o * m];
    d_host.fill(0.0);
    for i in 0..nc {
        d_host[i * (m + 1)] = 2.0;
    }
    for t in 0..a {
        d_host[(nc + t) * m + nc..(nc + t) * m + nc + a]
            .copy_from_slice(&gamma[t * a..(t + 1) * a]);
    }
    let (mut coulomb, mut rest) = split_at_mut(scratch, q);
    let (mut d, mut y) = split_at_mut(&mut rest, o * m);
    let up = on.upload(&mut d, host)?;
    if o == 0 || q == 0 {
        return Ok(up);
    }
    let (mi, qi, oi) = (
        blas_extent("caspt2 fock: n_mo", m)?,
        blas_extent("caspt2 fock: n_aux", q)?,
        blas_extent("caspt2 fock: the occupied orbitals", o)?,
    );
    let (mq_i, oq_i, om_i, mm_i) = (
        blas_extent("caspt2 fock: n_mo n_aux", m * q)?,
        blas_extent("caspt2 fock: n_occ n_aux", o * q)?,
        blas_extent("caspt2 fock: n_occ n_mo", o * m)?,
        blas_extent("caspt2 fock: n_mo²", m * m)?,
    );
    let (mq, oq) = (i64::from(mq_i), i64::from(oq_i));

    // Coulomb: d_Q over B's occupied rows, then f += Bᵀ d.
    gpu.gemv(OP_N, qi, om_i, 1.0, b, qi, &d, 0.0, &mut coulomb)?;
    gpu.gemv(
        OP_T,
        qi,
        mm_i,
        1.0,
        b,
        qi,
        &coulomb,
        1.0,
        &mut part_mut(f, 0, m * m),
    )?;

    // Exchange, a batch of rows p at a time: Y_p[Q, r] = Σ_s B[p, s, Q]
    // D[s, r], then f[p, p′] −= ½ Σ_{r, Q} Y_p[Q, r] B[p′, r, Q].
    let width = ((y.len() / (o * q)).max(1)).min(m);
    for p0 in (0..m).step_by(width) {
        let w = width.min(m - p0);
        let wi = blas_extent("caspt2 fock: a batch of rows", w)?;
        let rows = part(b, p0 * m * q, (w - 1) * m * q + o * q);
        gpu.gemm_strided_batched(
            OP_N, OP_N, qi, oi, oi, 1.0, &rows, qi, mq, &d, mi, 0, 0.0, &mut y, qi, oq, wi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            wi,
            mi,
            oq_i,
            -0.5,
            &y,
            oq_i,
            b,
            mq_i,
            1.0,
            &mut part_mut(f, p0, (m - 1) * m + w),
            mi,
        )?;
    }
    Ok(up)
}

/// The canonical core and virtual orbital energies and the active Fock,
/// on the host, from which E0 is read.
#[derive(Clone, Debug, PartialEq)]
pub struct Canonical {
    /// The whole core's, frozen first, ascending: the classes read
    /// `e_core[frozen..]`.
    pub e_core: Vec<f64>,
    /// f_tu, `n_act²` row-major.
    pub f_act: Vec<f64>,
    /// The virtuals', ascending.
    pub e_virt: Vec<f64>,
}

impl Canonical {
    /// Whether f_tu is F̂′'s over `spec`: zero between its subspaces.
    #[debug_requires(
        eq!(self.f_act.len(), spec.ras().iter().sum::<usize>().pow(2)),
        "f_tu is over the spec's orbitals"
    )]
    #[must_use]
    pub(crate) fn block_diagonal_in(&self, spec: &ras::Spec) -> bool {
        let a = self.f_act.len().isqrt();
        (0..a * a).all(|k| {
            let (t, u) = (k / a, k % a);
            subspace(spec, t) == subspace(spec, u) || self.f_act[k] == 0.0
        })
    }

    /// E0^act = Σ_tu f_tu γ_tu of the state whose active density is
    /// `gamma`, `n_act²`.
    #[debug_requires(eq!(gamma.len(), self.f_act.len()), "γ is n_act²")]
    #[must_use]
    pub fn e0_act(&self, gamma: &[f64]) -> f64 {
        self.f_act.iter().zip(gamma).map(|(f, g)| f * g).sum()
    }

    /// E0 = 2 Σ_i f_ii + E0^act over the whole core: the state's own over
    /// its Fock, or a rotated state's over the average's.
    ///
    /// ```
    /// use fb_mrpt::caspt2::Canonical;
    ///
    /// let fock = Canonical { e_core: vec![-2.0], f_act: vec![-0.5, 0.1, 0.1, 0.3], e_virt: vec![] };
    /// assert_eq!(fock.e0(&[2.0, 0.0, 0.0, 0.0]), -5.0);
    /// ```
    #[debug_requires(eq!(gamma.len(), self.f_act.len()), "γ is n_act²")]
    #[must_use]
    pub fn e0(&self, gamma: &[f64]) -> f64 {
        2.0 * self.e_core.iter().sum::<f64>() + self.e0_act(gamma)
    }
}

/// The device doubles of scratch [`canonicalize`] takes at `n_ao` AOs:
/// [`canonical::scratch_len`]'s, and never under the `n_mo²` of `f R`.
///
/// # Errors
/// `lwork`'s refusal.
pub fn canonicalize_scratch(
    space: &Space,
    n_ao: usize,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    let dims = (space.n_mo(), space.n_core(), space.counts.act);
    Ok(canonical::scratch_len(n_ao, dims, lwork)?.max(space.n_mo().pow(2)))
}

/// Makes the core and the virtual orbitals canonical over `fock`, f in the
/// orbitals of `c`, on `gpu`'s stream.
///
/// `c` is `n_ao × n_mo` column-major: [`canonical::canonicalize`] over the
/// whole core leaves C R in `c` and R in `r`, and `out` (`n_mo²`) becomes
/// `Rᵀ f R`, its core and virtual blocks diagonal. f_tu then comes down
/// into `host` (at least `n_mo max(1, n_act)` doubles), and the energies
/// and f_tu are returned, with `host` and `host_info` read.
///
/// # Errors
/// An enqueue's or a read's failure; `canonicalize`'s `Numerical` for a
/// failed eigensolve.
#[debug_requires(
    le!(space.n_mo().pow(2), fock.len()) && le!(space.n_mo().pow(2), out.len()),
    "f and out hold n_mo²"
)]
#[debug_requires(
    le!(space.n_mo() * space.counts.act.max(1), host.len()),
    "the host end holds the energies and f's active rows"
)]
#[debug_requires(
    le!(space.n_mo().pow(2), scratch.len()),
    "the scratch holds f R"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "canonicalize's operands and the rotated Fock"
)]
pub fn canonicalize<H, I>(
    gpu: &GpuResources,
    space: &Space,
    n_ao: usize,
    fock: &impl DeviceSlice<f64>,
    c: &mut impl DeviceSliceMut<f64>,
    r: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    host: H,
    host_info: I,
) -> Result<(Canonical, H, I)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    #[expect(
        clippy::disallowed_macros,
        reason = "n_mo orbital energies, the canonicalization's host result"
    )]
    let mut energies = vec![0.0; m];
    let (up, host_info) = canonical::canonicalize(
        gpu,
        n_ao,
        (m, nc, a),
        fock,
        c,
        r,
        scratch,
        info,
        host,
        host_info,
        &mut energies,
    )?;
    let host = turn_read!(up)?;

    // out = Rᵀ (f R); f is symmetric, so its row-major and column-major
    // readings agree.
    let mut fr = part_mut(scratch, 0, m * m);
    fb_recipes::congruence(
        gpu,
        (m, m, m, m),
        (OP_T, &*r),
        fock,
        (OP_N, &*r),
        (1.0, 0.0),
        &mut fr,
        out,
    )?;

    let rows = part(&*out, nc * m, a * m);
    let host = turn_read!(gpu.stream().download(host, &rows)?)?;
    let f_act = (0..a)
        .flat_map(|t| host[t * m + nc..t * m + nc + a].iter().copied())
        .collect();
    let canonical = Canonical {
        e_core: energies[..nc].to_vec(),
        f_act,
        e_virt: energies[nc + a..].to_vec(),
    };
    Ok((canonical, host, host_info))
}

/// F̂′ over `spec`'s subspaces (the module's "The Fock"): f_tu zeroed for
/// t and u in different RAS subspaces in `fock` (`n_mo²`, enqueued on
/// `gpu`'s stream) and in `canonical`'s f_tu, every other element as it
/// is.
///
/// # Errors
/// An enqueue's failure.
#[debug_requires(
    eq!(spec.ras().iter().sum::<usize>(), space.counts.act)
        && eq!(canonical.f_act.len(), space.counts.act.pow(2)),
    "the spec and f_tu are over the active orbitals"
)]
#[debug_requires(le!(space.n_mo().pow(2), fock.len()), "f holds n_mo²")]
pub fn block_diagonal(
    gpu: &GpuResources,
    space: &Space,
    spec: &ras::Spec,
    fock: &mut impl DeviceSliceMut<f64>,
    canonical: &mut Canonical,
) -> Status {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let [n1, n2, _] = spec.ras();
    let starts = [0, n1, n1 + n2, a];
    for t in 0..a {
        for s in 0..3 {
            let (from, to) = (starts[s], starts[s + 1]);
            if s == subspace(spec, t) || from == to {
                continue;
            }
            canonical.f_act[t * a + from..t * a + to].fill(0.0);
            let at = (nc + t) * m + nc + from;
            gpu.stream().zero(&mut part_mut(fock, at, to - from))?;
        }
    }
    Ok(())
}

/// The RAS subspace of `spec`'s active orbital `t`: 0, 1 or 2 for RAS1,
/// RAS2 and RAS3.
fn subspace(spec: &ras::Spec, t: usize) -> usize {
    let [n1, n2, _] = spec.ras();
    usize::from(t >= n1) + usize::from(t >= n1 + n2)
}

/// What becomes of the class functions that refill the core over a
/// core-excited reference (`docs/caspt2.md`, "The classes").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Refilling {
    /// Projected out of the first-order space.
    #[default]
    Project,
    /// Kept, as OpenMolcas keeps them: a test's switch, which no config
    /// key reads.
    Keep,
}

/// Holds one state's arrays the classes read, each dense row-major on gpu0
/// but the canonical energies, which the host reads.
///
/// The energy is a function of `(h, B, c)` through them, B through the MO
/// blocks and the Fock, the CI vector through the RDMs (`docs/caspt2.md`,
/// "What a gradient will read").
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    /// The orbital spaces.
    pub space: Space,
    /// B's MO blocks over the canonical orbitals' correlated frame, as
    /// [`crate::integrals::mo_blocks`] writes them.
    pub blocks: MoBlocks<Part<'a, f64>>,
    /// f over the canonical orbitals, `n_mo²`, its blocks
    /// [`Space::block`]'s.
    pub fock: Part<'a, f64>,
    /// Its orbital energies and f_tu.
    pub canonical: &'a Canonical,
    /// F^I = h + Σ_i [2 (pq|ii) − (pi|iq)] over the whole core, over the
    /// canonical orbitals, `n_mo²`: the one-body part of H the right-hand
    /// sides of Sr, Si and Sir read, at its blocks [`Space::block`]'s.
    pub inactive: Part<'a, f64>,
    /// E0 of the state.
    pub e0: f64,
    /// The spin-summed 1-RDM ⟨E_pq⟩, `n_act²`.
    pub dm1: Part<'a, f64>,
    /// ⟨E_pq E_rs⟩, `n_act⁴`.
    pub dm2: Part<'a, f64>,
    /// ⟨E_pq E_rs E_tu⟩, `n_act⁶`.
    pub dm3: Part<'a, f64>,
    /// ⟨E_pq E_rs E_tu F⟩, `n_act⁶`, the contracted 4-RDM over f_tu
    /// (`fb_ci::rdm::rdm4_f`'s): Sr's and Si's Fock blocks read it, and
    /// refuse inputs that hold none.
    pub dm4f: Option<Part<'a, f64>>,
    /// A RAS reference's spec, whose subspaces f_tu is zero between
    /// ([`block_diagonal`]); none over a CAS.
    pub ras: Option<ras::Spec>,
    /// Whether the core-refilling functions are projected out, over a spec
    /// whose `min_holes` is above 0; read over no other.
    pub refilling: Refilling,
}
