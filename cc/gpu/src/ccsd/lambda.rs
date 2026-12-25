//! The Λ phase of the closed-shell DF-CCSD gradient
//! (`docs/ccsd_gradient.md`, "Λ"): every term of Λ2's residual but its
//! ladder, a task a block of active occupied orbitals ([`LambdaPhase`]),
//! beside Λ1's, which the density phase forms by aux batch over Γ̃3's
//! blocks
//! ([`DensityPhase::run_lambda_share`](crate::ccsd::density::DensityPhase::run_lambda_share));
//! the host's copy of `B̃_vv` with its virtual indices exchanged, over
//! which the ladder phase forms Λ2's ladder
//! ([`LambdaPhase::exchange`]); the start `λ = t`; and the gather of the
//! tasks' rows, on the host or onto gpu0. Written from the safe wrappers alone: the
//! contraction and the permute-add of this crate.
//!
//! And the Λ iteration over them ([`iterate`]), the `ccsd_lambda`
//! step's body: the start at the converged amplitudes, then the turns, the
//! sum on gpu0, the Jacobi update and DIIS, over the CCSD iteration's
//! [`Cut`](crate::ccsd::iteration::Cut) and host helpers; its cut and
//! layout beside it ([`Phases`], [`least`], [`wide`], [`phases`],
//! [`layout_of`], [`gpu_of`], [`gpu0_of`], [`Work`]).

#![forbid(unsafe_code)]

mod cut;
mod gpu0;
mod start;
mod turn;

pub use cut::{
    Gpu0, OnGpu, Phases, Tenants, Work, gpu_of, gpu0_of, layout_of, least, phases, wide,
};
pub use turn::{Context, Converged, Options, iterate};

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Part, Ring, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::residual::{Spec, scratch};

/// The Λ phase of a closed-shell DF-CCSD gradient on one GPU, cut from the
/// device bytes its caller grants beside the amplitudes' resident tensors:
/// the occupied block width, and how many virtual rows of `B̃_vv` it holds
/// at once.
///
/// With `λ̄ = 2 λ2` and the page's adjoints of the residual's
/// intermediates, formed once a share, whole, from `λ1`, `λ2`, `t2` and `u`
/// (`docs/ccsd_gradient.md`, "Λ"):
///
/// ```text
/// F̄_bc = Σ_ija λ̄_ij^ab t_ij^ac          F̄_kj = −Σ_iab λ̄_ij^ab t_ik^ab
/// X̄_kiac = −½ Σ_jb λ̄_ij^ab t_kj^bc − Σ_jb λ̄_ij^ba t_kj^bc
/// Ȳ_aikc = ½ Σ_jb λ̄_ij^ab u_jk^bc        W̄_klij = ½ Σ_ab λ̄_ij^ab t_kl^ab
/// Z̄_Q,id = Σ_a λ_ia B̃_Q,ad              V̄_Q,ka = Σ_i B̃_Q,ki λ_ia
/// ```
///
/// a task is a block K of `width` active occupied orbitals, the last one
/// ragged. It forms the residual's `W_klij`, `X_kiac` and `Y_aikc` for its
/// own k, `n_act³ w` and `n_act n_vir² w` doubles, and writes rows K of
///
/// ```text
/// Ŝ^Λ = ½ (t̄′ + 2 ū − ūᵀ)        g2 = t̄^lad + Ŝ^Λ + P Ŝ^Λ
/// ```
///
/// once, `t̄′` every term of the page's t̄ but the ladder's and `ū` its ū,
/// `ūᵀ` exchanging a and b and `P x_ij^ab = x_ji^ba`. Since g2 is
/// `sym(t̄ + 2 ū − ūᵀ)`, a term of t̄ or ū may be taken in its pair
/// transpose, `x_ij^ab → x_ji^ba`, without changing g2; each is written in
/// whichever order puts the task's k first:
///
/// ```text
/// t̄_klab += Σ_ij λ_ij^ab W_klij                  t̄_ijcd += Σ_kl W̄_klij (kc|ld)
/// t̄_kjbc −= Σ_ia λ_ij^ab X_kiac                  t̄_kjac −= 2 Σ_ib λ_ij^ab X_kibc
/// t̄_liad −= ½ Σ_kc X̄_kiac (kd|lc)
/// t̄_ijac += 2 Σ_b λ_ij^ab F′_bc                  t̄_ikab −= 2 Σ_j λ_ij^ab F′_kj
/// ū_ijab += (ia|jb)                              ū_ikac += λ_ia F̃_kc
/// ū_kicd += Σ_Q B_Q,kc Z̄_Q,id                    ū_klac −= Σ_Q V̄_Q,ka B_Q,lc
/// ū_kjcb += Σ_ia λ_ij^ab Y_aikc                  (the page's ū_jkbc, pair-transposed)
/// ū_ilad += ½ Σ_kc Ȳ_aikc L_ldkc                 L_ldkc = 2 (ld|kc) − (lc|kd)
/// ū_klbd −= Σ_c F̄_bc (ld|kc)                     ū_ljcd += Σ_k F̄_kj (kd|lc)
/// ```
///
/// The ladder's term, `t̄^lad_ijcd = Σ_ab λ_ij^ab (ac|bd)~`, is the ladder
/// phase's ([`LadderPhase`]) with `λ2` in `t2`'s place, over the host copy
/// of `B̃_vv` with its two virtual indices exchanged that
/// [`exchange`](LambdaPhase::exchange) writes;
/// `g2 = t̄^lad + Ŝ^Λ + P Ŝ^Λ`, an element in that order, is
/// [`ResidualPhase::sum`]'s on gpu0 over the ladder's and this phase's
/// result there, the other GPUs' rows placed by
/// [`gather_rest`](LambdaPhase::gather_rest) (or the host's
/// [`ResidualPhase::omega`] over the [`gather`](LambdaPhase::gather)ed
/// result, the same element for element), and the Jacobi step
/// `λ += g / D` is [`ResidualPhase::update`]'s, `λ1` and `λ2` in `t1`'s
/// and `t2`'s places.
///
/// **Λ1** is not this phase's walk: its residual, the virtual-occupied
/// element of the dressed generalized Fock matrix's commutator, reads
/// Γ̃3's occupied-occupied, virtual-occupied and virtual-virtual blocks,
/// which the density phase forms by aux batch, the ladder's part
/// included, and contracts into g1 as they are formed
/// ([`DensityPhase::run_lambda_share`], [`DensityPhase::gather_lambda`]),
/// keeping none of Γ̃3 past the batch. The caller writes that g1 into the
/// result's Λ1 part before the sum.
///
/// [`DensityPhase::run_lambda_share`]: crate::ccsd::density::DensityPhase::run_lambda_share
/// [`DensityPhase::gather_lambda`]: crate::ccsd::density::DensityPhase::gather_lambda
///
/// **The left sigma** of EOM-CCSD, `L A = ∂(L·Ω)/∂t`, is this residual
/// with a left vector in λ's place and its inhomogeneous terms off
/// (`docs/eom_ccsd.md`, "The left sigma"): the same entries, on
/// [`homogeneous`](LambdaPhase::homogeneous)'s phase here and
/// [`DensityPhase::homogeneous`]'s for Λ1, the ladder's term unchanged.
///
/// [`DensityPhase::homogeneous`]: crate::ccsd::density::DensityPhase::homogeneous
///
/// **The tangent** of these rows in their integrals at fixed t and λ,
/// the DF-CCSD Hessian's
/// ([`hessian::lambda::run_share`](crate::ccsd::hessian::lambda::run_share)),
/// is the same walk over first-order blocks, on
/// [`tangent`](LambdaPhase::tangent)'s phase, whose scratch holds the
/// first-order adjoints and slab beside the plain ones.
///
/// `B̃_vv` comes from its host slab through a pinned staging buffer into
/// the phase's own scratch, as [`ResidualPhase`]'s does. **Resident** when
/// the grant holds it whole beside a block of one orbital: uploaded once a
/// share, at the widest block that fits. **Streamed** otherwise: a block
/// of [`vir_width`](LambdaPhase::vir_width) virtual rows at a time, once
/// for `Z̄` and once a task. Every other operand is the caller's, resident
/// on the device; `λ1` and `λ2` among them, beside `t1` and `t2`
/// ([`resident_len`](LambdaPhase::resident_len)).
///
/// **Over several GPUs** the tasks are dealt in the walk's order, K
/// ascending: task `p` is GPU `p mod n`'s ([`run_share`]). One phase serves
/// them all, cut from the smallest grant any GPU has; each GPU forms the
/// adjoints itself. Each row of the result is written by one task, and
/// [`gather`] (or [`gather_rest`](LambdaPhase::gather_rest), onto gpu0)
/// takes it from the GPU that ran it, so the result does not depend on the
/// GPU count.
///
/// [`LadderPhase`]: crate::ccsd::ladder::LadderPhase
/// [`ResidualPhase`]: crate::ccsd::residual::ResidualPhase
/// [`ResidualPhase::omega`]: crate::ccsd::residual::ResidualPhase::omega
/// [`ResidualPhase::sum`]: crate::ccsd::residual::ResidualPhase::sum
/// [`ResidualPhase::update`]: crate::ccsd::residual::ResidualPhase::update
/// [`run_share`]: LambdaPhase::run_share
/// [`gather`]: LambdaPhase::gather
///
/// ```
/// use fb_cc::ccsd::lambda::LambdaPhase;
///
/// // 120 aux functions, 4 active occupied orbitals, 20 virtuals.
/// let (q, o, v) = (120, 4, 20);
/// // Everything fits: B̃_vv resident, one task.
/// let phase = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == o && phase.vir_width() == v);
/// // The least: λ1 and λ2 resident, one occupied orbital a task and one
/// // virtual row at a time.
/// let least = 8 * LambdaPhase::resident_len(o, v) + LambdaPhase::bytes(q, o, v, 1, 1);
/// let phase = LambdaPhase::new(q, o, v, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1 && phase.vir_width() == 1);
/// assert_eq!(8 * phase.device_len(), LambdaPhase::bytes(q, o, v, 1, 1));
/// // A byte under it is refused, naming the bytes and λ2's.
/// let refused = LambdaPhase::new(q, o, v, least - 1).unwrap_err().to_string();
/// assert!(refused.contains(&least.to_string()) && refused.contains("λ2"));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LambdaPhase {
    n_aux: usize,
    n_act: usize,
    n_vir: usize,
    width: usize,
    vir_width: usize,
    homogeneous: bool,
    tangent: bool,
}

/// The first-order partners of the integrals a bilinear term of the
/// phase reads, for its tangent in its integrals
/// ([`hessian::lambda`](crate::ccsd::hessian::lambda)): `B̃ˣ_oo`, `Bˣ_ov`
/// and `B̃ˣ_vo` in their slabs' layouts, and the host slab of `B̃ˣ_vv`.
#[derive(Clone, Copy)]
pub(crate) struct Partners<'a> {
    pub(crate) oo_x: Part<'a, f64>,
    pub(crate) ov_x: Part<'a, f64>,
    pub(crate) vo_x: Part<'a, f64>,
    pub(crate) vv_x: &'a [f64],
}

/// What a run of the phase forms: its rows, their tangent in their
/// integrals at their first-order partners, or their tangent in t2 at
/// fixed integrals and λ.
#[derive(Clone, Copy)]
pub(crate) enum Along<'a> {
    Rows,
    Integrals(Partners<'a>),
    Amplitudes,
}

impl LambdaPhase {
    /// The doubles `λ1` and `λ2` take, `n_act n_vir + n_act² n_vir²`: what
    /// the phase adds to the amplitudes' resident set on every GPU, which
    /// the caller holds and [`new`](LambdaPhase::new) counts against its
    /// grant. Saturating.
    #[must_use]
    pub fn resident_len(n_act: usize, n_vir: usize) -> usize {
        let ov = n_act.saturating_mul(n_vir);
        ov.saturating_add(ov.saturating_mul(ov))
    }

    /// The device scratch bytes a phase of blocks of `width` occupied
    /// orbitals and `vir_width` virtual rows of `B̃_vv` takes, its
    /// [`device_len`](LambdaPhase::device_len) in bytes, `vir_width`
    /// `n_vir` being the resident regime; `usize::MAX` past a `usize` or
    /// past the gemm's 32-bit extents. At widths of one it is the least
    /// scratch the phase runs at.
    #[debug_requires(
        lt!(0, width) && le!(width, n_act) && lt!(0, vir_width) && le!(vir_width, n_vir),
        "the widths are of one orbital to every orbital"
    )]
    #[must_use]
    pub fn bytes(
        n_aux: usize,
        n_act: usize,
        n_vir: usize,
        width: usize,
        vir_width: usize,
    ) -> usize {
        LambdaPhase::sized((n_aux, n_act, n_vir), width, vir_width, false)
    }

    /// [`bytes`](LambdaPhase::bytes) of the phase
    /// [`tangent`](LambdaPhase::tangent) cuts.
    #[debug_requires(
        lt!(0, width) && le!(width, n_act) && lt!(0, vir_width) && le!(vir_width, n_vir),
        "the widths are of one orbital to every orbital"
    )]
    #[must_use]
    pub fn tangent_bytes(
        n_aux: usize,
        n_act: usize,
        n_vir: usize,
        width: usize,
        vir_width: usize,
    ) -> usize {
        LambdaPhase::sized((n_aux, n_act, n_vir), width, vir_width, true)
    }

    /// The scratch bytes of the phase at these widths, for the tangent's
    /// cut or the plain one's.
    fn sized(
        (n_aux, n_act, n_vir): (usize, usize, usize),
        width: usize,
        vir_width: usize,
        tangent: bool,
    ) -> usize {
        LambdaPhase {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
            homogeneous: false,
            tangent,
        }
        .device_len()
        .saturating_mul(size_of::<f64>())
    }

    /// The phase over `n_act` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of each GPU
    /// beside the amplitudes' resident tensors: `λ1` and `λ2`
    /// ([`resident_len`](LambdaPhase::resident_len)) and the scratch,
    /// `B̃_vv` resident at the widest occupied block that fits it whole,
    /// else streamed at the widest block that fits beside one virtual row,
    /// and then the widest virtual block beside that.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under the least, `λ1` and `λ2` with
    /// [`bytes`](LambdaPhase::bytes) at widths of one, naming both and
    /// `λ2`'s bytes.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn new(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        LambdaPhase::cut((n_aux, n_act, n_vir), device_bytes, false)
    }

    /// The phase for g2's tangent in its integrals
    /// ([`hessian::lambda`](crate::ccsd::hessian::lambda)), cut as
    /// [`new`](LambdaPhase::new) cuts at
    /// [`tangent_bytes`](LambdaPhase::tangent_bytes): its scratch holds
    /// `Z̄ˣ` and `V̄ˣ` beside `Z̄` and `V̄`, and the rows of `B̃ˣ_vv` beside
    /// those of `B̃_vv`.
    ///
    /// ```
    /// use fb_cc::ccsd::lambda::LambdaPhase;
    ///
    /// let (q, o, v) = (120, 4, 20);
    /// let least = 8 * LambdaPhase::resident_len(o, v) + LambdaPhase::tangent_bytes(q, o, v, 1, 1);
    /// let phase = LambdaPhase::tangent(q, o, v, least).unwrap();
    /// assert!(phase.width() == 1 && phase.vir_width() == 1);
    /// assert_eq!(8 * phase.device_len(), LambdaPhase::tangent_bytes(q, o, v, 1, 1));
    /// assert!(LambdaPhase::tangent(q, o, v, least - 1).is_err());
    /// // Its scratch is past the plain phase's at the same widths.
    /// assert!(LambdaPhase::tangent_bytes(q, o, v, 1, 1) > LambdaPhase::bytes(q, o, v, 1, 1));
    /// ```
    ///
    /// # Errors
    /// [`new`](LambdaPhase::new)'s, at its bytes.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn tangent(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        LambdaPhase::cut((n_aux, n_act, n_vir), device_bytes, true)
    }

    /// [`new`](LambdaPhase::new)'s and [`tangent`](LambdaPhase::tangent)'s
    /// cut.
    fn cut(
        (n_aux, n_act, n_vir): (usize, usize, usize),
        device_bytes: usize,
        tangent: bool,
    ) -> Result<Self> {
        let dims = (n_aux, n_act, n_vir);
        let resident = LambdaPhase::resident_len(n_act, n_vir).saturating_mul(size_of::<f64>());
        let fits =
            |w, nv| resident.saturating_add(Self::sized(dims, w, nv, tangent)) <= device_bytes;
        // Top down, not budget::widest_in: it rests on no monotone fit.
        let widest = |top: usize, fits: &dyn Fn(usize) -> bool| (1..=top).rev().find(|&w| fits(w));
        let phase = |width, vir_width| LambdaPhase {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
            homogeneous: false,
            tangent,
        };
        if let Some(w) = widest(n_act, &|w| fits(w, n_vir)) {
            return Ok(phase(w, n_vir));
        }
        if let Some(w) = widest(n_act, &|w| fits(w, 1)) {
            let nv = widest(n_vir, &|nv| fits(w, nv)).unwrap_or(1);
            return Ok(phase(w, nv));
        }
        let least = resident.saturating_add(Self::sized(dims, 1, 1, tangent));
        let l2 = (n_act * n_vir)
            .saturating_pow(2)
            .saturating_mul(size_of::<f64>());
        Err(Error::config(format!(
            "the CCSD Λ phase takes at least {least} bytes of each GPU beside the amplitudes' \
             resident tensors, λ1 and λ2 resident beside t1 and t2 (λ2 {l2} bytes) and its \
             scratch, over the {device_bytes} granted"
        )))
    }

    /// The phase with g's inhomogeneous term off, `ū_ijab += (ia|jb)`, the
    /// one of this phase's terms that does not hold λ: with a left vector
    /// `(L1, L2)` in λ's place its rows are those of the left sigma `L A`,
    /// `g(L) − g(0)` (`docs/eom_ccsd.md`, "The left sigma"), in λ's
    /// normalisation. Its cut and every other term are this phase's.
    ///
    /// ```
    /// use fb_cc::ccsd::lambda::LambdaPhase;
    ///
    /// let phase = LambdaPhase::new(120, 4, 20, usize::MAX).unwrap();
    /// let left = phase.homogeneous();
    /// assert_ne!(left, phase);
    /// assert_eq!((left.width(), left.device_len()), (phase.width(), phase.device_len()));
    /// ```
    #[must_use]
    pub fn homogeneous(self) -> Self {
        LambdaPhase {
            homogeneous: true,
            ..self
        }
    }

    /// The active occupied orbitals a task's block holds.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The virtual rows of `B̃_vv` held at once: all of them when
    /// resident.
    #[must_use]
    pub fn vir_width(&self) -> usize {
        self.vir_width
    }

    /// Whether `B̃_vv` is held whole in the scratch, uploaded once a
    /// share; otherwise a virtual block at a time, once for `Z̄` and once a
    /// task.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.vir_width == self.n_vir
    }

    /// Whether [`tangent`](LambdaPhase::tangent) cut the phase.
    pub(crate) fn takes_tangent(&self) -> bool {
        self.tangent
    }

    /// `(n_aux, n_act, n_vir)`.
    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        (self.n_aux, self.n_act, self.n_vir)
    }

    /// `n_act² n_vir²`, the doubles' amplitudes.
    fn amplitudes(&self) -> usize {
        let ov = self.n_act * self.n_vir;
        ov * ov
    }

    /// The doubles of the scratch's parts, in the order
    /// [`run_share`](LambdaPhase::run_share) cuts it: the adjoints `F̄_vv`,
    /// `F̄_oo`, `X̄`, `Ȳ`, `W̄`, `Z̄` and `V̄`; a task's `W`, `X`, `Y` and
    /// `ū`; the rows of `B̃_vv`; for the tangent `Z̄ˣ`, `V̄ˣ` and the rows of
    /// `B̃ˣ_vv`, none otherwise; and the contractions' scratch. Saturating.
    fn parts(&self) -> [usize; 16] {
        let (q, o, v, w, nv) = (
            self.n_aux,
            self.n_act,
            self.n_vir,
            self.width,
            self.vir_width,
        );
        let product = |xs: &[usize]| xs.iter().fold(1usize, |n, &x| n.saturating_mul(x));
        let specs: Vec<Spec> = (self.setup_specs((0, nv)).into_iter())
            .chain(self.task_specs((0, w), (0, nv)))
            .collect();
        let first = usize::from(self.tangent);
        [
            product(&[v, v]),
            product(&[o, o]),
            product(&[o, o, v, v]),
            product(&[o, o, v, v]),
            product(&[o, o, o, o]),
            product(&[o, v, q]),
            product(&[o, v, q]),
            product(&[w, o, o, o]),
            product(&[w, o, v, v]),
            product(&[w, o, v, v]),
            product(&[w, o, v, v]),
            product(&[nv, v, q]),
            product(&[first, o, v, q]),
            product(&[first, o, v, q]),
            product(&[first, nv, v, q]),
            scratch(&specs),
        ]
    }

    /// The device scratch, in doubles, the phase takes, so eight times it
    /// is the bytes the phase uses of its grant beside `λ1` and `λ2`.
    #[must_use]
    pub fn device_len(&self) -> usize {
        self.parts()
            .iter()
            .fold(0usize, |n, &x| n.saturating_add(x))
    }

    /// The pinned staging [`run_share`](LambdaPhase::run_share) takes, in
    /// doubles: [`vir_width`](LambdaPhase::vir_width) virtual rows of
    /// `B̃_vv`, `n_aux × n_vir` each.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.vir_width * self.n_vir * self.n_aux
    }

    /// The doubles of a share's result and of [`gather`](LambdaPhase::gather)'s,
    /// laid out as [`ResidualPhase::out_len`] says, so
    /// [`ResidualPhase::omega`] and [`ResidualPhase::update`] take it: Λ2's
    /// `Ŝ^Λ`, `n_act² n_vir²`, then Λ1's `n_act n_vir`.
    ///
    /// [`ResidualPhase::out_len`]: crate::ccsd::residual::ResidualPhase::out_len
    /// [`ResidualPhase::omega`]: crate::ccsd::residual::ResidualPhase::omega
    /// [`ResidualPhase::update`]: crate::ccsd::residual::ResidualPhase::update
    #[must_use]
    pub fn out_len(&self) -> usize {
        self.amplitudes() + self.n_act * self.n_vir
    }

    /// The tasks, K ascending, each with its index in that order, the one
    /// a deal goes by, and its block's first orbital and width: one walk
    /// for [`run_share`](LambdaPhase::run_share) and
    /// [`gather`](LambdaPhase::gather).
    fn tasks(&self) -> impl Iterator<Item = (usize, (usize, usize))> {
        chunk_ranges(0..self.n_act, self.width)
            .map(|block| (block.start, block.len()))
            .enumerate()
    }

    /// The virtual block A `(a0, na)` of `B̃_vv` as the scratch holds it.
    fn vv_block(&self, (a0, na): (usize, usize)) -> Block {
        let (q, v) = (self.n_aux, self.n_vir);
        if self.resident() {
            Block::of(&[v, v, q], &[a0, 0, 0], &[na, v, q])
        } else {
            Block::whole(&[na, v, q])
        }
    }

    /// The adjoints' contractions, formed once a share, in the order
    /// [`run_share`](LambdaPhase::run_share) runs them; the last, `Z̄`'s,
    /// over the virtual block A `(a0, na)` of `B̃_vv`.
    fn setup_specs(&self, (a0, na): (usize, usize)) -> [Spec; 8] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let whole = Block::whole;
        let t4 = whole(&[o, o, v, v]);
        [
            // F̄_vv, F̄_oo: λ2, t2.
            ("ijab,ijac->bc", t4, t4, whole(&[v, v])),
            ("ijab,ikab->kj", t4, t4, whole(&[o, o])),
            // X̄: λ2, t2, twice.
            ("ijab,kjbc->kiac", t4, t4, t4),
            ("ijba,kjbc->kiac", t4, t4, t4),
            // Ȳ: λ2, u, as [a, i, k, c].
            ("ijab,jkbc->aikc", t4, t4, whole(&[v, o, o, v])),
            // W̄: λ2, t2.
            ("ijab,klab->klij", t4, t4, whole(&[o, o, o, o])),
            // V̄: B̃_oo, λ1, as [k, a, Q].
            (
                "ikQ,ia->kaQ",
                whole(&[o, o, q]),
                whole(&[o, v]),
                whole(&[o, v, q]),
            ),
            // Z̄: λ1 columns A, B̃_vv block A, as [i, d, Q].
            (
                "ia,adQ->idQ",
                Block::of(&[o, v], &[0, a0], &[o, na]),
                self.vv_block((a0, na)),
                whole(&[o, v, q]),
            ),
        ]
    }

    /// The contractions of the task over block K `(k0, nk)`, the first over
    /// the virtual block A `(a0, na)` of `B̃_vv`, in the order
    /// [`run_share`](LambdaPhase::run_share) runs them.
    fn task_specs(&self, (k0, nk): (usize, usize), (a0, na): (usize, usize)) -> [Spec; 22] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let t4 = [o, o, v, v];
        let whole = Block::whole;
        let all = whole(&t4);
        // Rows K of an amplitude-shaped tensor, and its columns K.
        let rows = Block::of(&t4, &[k0, 0, 0, 0], &[nk, o, v, v]);
        let cols = Block::of(&t4, &[0, k0, 0, 0], &[o, nk, v, v]);
        // B̃_oo's columns K (B̃_Q,ki for k in K), B_ov's and V̄'s rows K.
        let oo_k = Block::of(&[o, o, q], &[0, k0, 0], &[o, nk, q]);
        let ov_k = Block::of(&[o, v, q], &[k0, 0, 0], &[nk, v, q]);
        let (oo, ov) = (whole(&[o, o, q]), whole(&[o, v, q]));
        // The task's own, k first.
        let (wk, xy) = (whole(&[nk, o, o, o]), whole(&[nk, o, v, v]));
        [
            // X's (ki|ac)~: B̃_oo columns K, B̃_vv block A → X columns A.
            (
                "ikQ,acQ->kiac",
                oo_k,
                self.vv_block((a0, na)),
                Block::of(&[nk, o, v, v], &[0, 0, a0, 0], &[nk, o, na, v]),
            ),
            // X: t2, (kd|lc) rows K.
            ("liad,kldc->kiac", all, rows, xy),
            // Y: (ai|kc)~ from B̃_vo and B_ov rows K; u and L's two.
            ("iaQ,kcQ->kiac", ov, ov_k, xy),
            ("ilad,lkdc->kiac", all, cols, xy),
            ("ilad,lkcd->kiac", all, cols, xy),
            // W: B̃_oo columns K, B̃_oo; (kc|ld) rows K, t2.
            ("ikQ,jlQ->klij", oo_k, oo, wk),
            ("klcd,ijcd->klij", rows, all, wk),
            // t̄ into Ŝ rows K: W, λ2; W̄ columns K, (kc|ld).
            ("klij,ijab->klab", wk, all, rows),
            (
                "klij,klcd->ijcd",
                Block::of(&[o, o, o, o], &[0, 0, k0, 0], &[o, o, nk, o]),
                all,
                rows,
            ),
            // X, λ2, twice.
            ("kiac,ijab->kjbc", xy, all, rows),
            ("kibc,ijab->kjac", xy, all, rows),
            // X̄, (kd|lc) rows K.
            ("kiac,lkcd->liad", all, rows, rows),
            // λ2 rows K, F′_vv; λ2 rows K, F′_oo.
            ("ijab,bc->ijac", rows, whole(&[v, v]), rows),
            ("ijab,kj->ikab", rows, whole(&[o, o]), rows),
            // ū rows K: B_ov rows K, Z̄; V̄ rows K, B_ov.
            ("kcQ,idQ->kicd", ov_k, ov, xy),
            ("kaQ,lcQ->klac", ov_k, ov, xy),
            // λ1 rows K, F̃_ov.
            (
                "ia,kc->ikac",
                Block::of(&[o, v], &[k0, 0], &[nk, v]),
                whole(&[o, v]),
                xy,
            ),
            // Y, λ2.
            ("kiac,ijab->kjcb", xy, all, xy),
            // Ȳ columns K, L's two.
            (
                "aikc,lkdc->ilad",
                Block::of(&[v, o, o, v], &[0, k0, 0, 0], &[v, nk, o, v]),
                all,
                xy,
            ),
            (
                "aikc,lkcd->ilad",
                Block::of(&[v, o, o, v], &[0, k0, 0, 0], &[v, nk, o, v]),
                all,
                xy,
            ),
            // F̄_vv, (ld|kc) rows K; F̄_oo, (kd|lc) rows K.
            ("bc,klcd->klbd", whole(&[v, v]), rows, xy),
            ("kj,lkcd->ljcd", whole(&[o, o]), rows, xy),
        ]
    }

    /// The start, `λ1 = t1` and `λ2 = t2`, on `gpu`'s stream.
    /// Enqueue-only.
    ///
    /// # Errors
    /// A permute's failure.
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.amplitudes())
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act² × n_vir²"
    )]
    pub fn start(
        &self,
        gpu: &GpuResources,
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &mut impl DeviceSliceMut<f64>,
        l2: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let (b1, b2) = (Block::whole(&[o, v]), Block::whole(&[o, o, v, v]));
        permute(gpu, 1.0, (t1, &b1), 0.0, (l1, &b1))?;
        permute(gpu, 1.0, (t2, &b2), 0.0, (l2, &b2))
    }

    /// `B̃_vv` with its two virtual indices exchanged into `out`, on the
    /// host: `out[Q + n_aux (c + n_vir a)] = B̃_Q,ca`, so the ladder phase
    /// over `out` with `λ2` in `t2`'s place forms
    /// `t̄^lad_ijcd = Σ_ab λ_ij^ab (ac|bd)~` at `[i, j, c, d]`: its
    /// `Σ_cd x_ij^cd (ac|bd)′` over `(ac|bd)′ = (ca|db)~`. `vv` is `B̃_vv`
    /// in its layout, `B̃_Q,ac` at `Q + n_aux (c + n_vir a)`.
    #[debug_requires(
        eq!(vv.len(), self.n_vir * self.n_vir * self.n_aux) && eq!(out.len(), vv.len()),
        "B̃_vv and its copy are n_vir × n_vir × n_aux"
    )]
    pub fn exchange(&self, vv: &[f64], out: &mut [f64]) {
        let (q, v) = (self.n_aux, self.n_vir);
        for a in 0..v {
            for c in 0..v {
                out[q * (c + v * a)..][..q].copy_from_slice(&vv[q * (a + v * c)..][..q]);
            }
        }
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream: `share` is
    /// `(k, n)`, GPU `k` of the `n` the phase is dealt over, and its tasks
    /// are those whose index, K ascending, is `k mod n`. A share with a
    /// task first forms the adjoints, whole; each task then writes its rows
    /// K of `out`'s `Ŝ^Λ`, `out[(k, j, a, b)]` at `b + v (a + v (j + o k))`.
    /// Nothing else of `out` is written, and nothing comes down: the caller
    /// downloads each GPU's `out` and [`gather`](LambdaPhase::gather)s them.
    ///
    /// The operands, each on this GPU, in the layouts of
    /// [`ResidualPhase::run_share`]:
    ///
    /// - `amplitudes`: `t2` and `u = 2 t2 − t2ᵀ`, `o × o × v × v`.
    /// - `lambda`: `λ1`, `o × v`, and `λ2`, `o × o × v × v` with
    ///   `λ_ij^ab = λ_ji^ba`, which is not checked.
    /// - `integrals`: the undressed `(ia|jb)` at `[i, j, a, b]`; the slabs
    ///   `B̃_oo`, `B̃_Q,ki` at `Q + n_aux (k + o i)`; `B_ov`, `B_Q,ia` at
    ///   `Q + n_aux (a + v i)`; and `B̃_vo`, `B̃_Q,ai` at `Q + n_aux (a + v i)`.
    /// - `fock`: `F̃_ov` (`o × v`), `F′_oo = F̃_oo + Φ_oo` (`[k, j]`) and
    ///   `F′_vv = F̃_vv − Φ_vv` (`[b, c]`), row-major.
    ///
    /// `vv` is the host slab of `B̃_vv`, `B̃_Q,ac` at `Q + n_aux (c + v a)`,
    /// uploaded into `scratch` through `staging` on `ring` as
    /// [`ResidualPhase::run_share`] uploads it. `scratch` is
    /// [`device_len`](LambdaPhase::device_len) doubles and `staging`
    /// [`staging_len`](LambdaPhase::staging_len); neither's contents on
    /// entry are read.
    ///
    /// [`ResidualPhase::run_share`]: crate::ccsd::residual::ResidualPhase::run_share
    ///
    /// # Errors
    /// A contraction's, a permute's or an upload's failure, or a fault a
    /// wait on the staging's copy surfaces; the staging is then leaked,
    /// since a copy of it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(vv.len(), self.n_vir * self.n_vir * self.n_aux),
        "B̃_vv is n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.out_len(), out.len()),
        "the scratch, the staging and the result hold what the phase declared"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the operands grouped as the residual phase groups them"
    )]
    pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        vv: &[f64],
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        lambda: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        fock: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        self.run(
            (share, gpu, ring),
            staging,
            vv,
            amplitudes,
            lambda,
            integrals,
            fock,
            Along::Rows,
            scratch,
            out,
        )
    }

    /// [`run_share`](LambdaPhase::run_share)'s body, and along
    /// [`Along::Integrals`] its tangent in its integrals: then
    /// `integrals`' `(ia|jb)` and `fock` are their first-order partners,
    /// every term linear in one integral reads them in its place, and each
    /// term bilinear in two blocks (`V̄`, `Z̄`, `(ki|ac)~`, `(ai|kc)~`,
    /// `(ki|lj)~` and ū's two in `B_ov`) is the sum of the two with one
    /// block first order, the partners' beside the zeroth-order one. Along
    /// [`Along::Amplitudes`] its tangent in t2: `amplitudes` are `t2ˣ` and
    /// `uˣ`, `fock`'s last two `F′ˣ_oo = Φˣ_oo` and `F′ˣ_vv = −Φˣ_vv`, every
    /// term holding no t2 is off and no slab is read, the rows being affine
    /// in t2. Along [`Along::Rows`] every sum is the residual's, in its
    /// order.
    #[allow(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the operands grouped as the residual phase groups them"
    )]
    #[allow(clippy::too_many_lines, reason = "every term of the page, in order")]
    pub(crate) fn run<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        (share, gpu, ring): ((usize, usize), &GpuResources, &ForkStream),
        staging: H,
        vv: &[f64],
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        lambda: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        fock: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        along: Along<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (q, v) = (self.n_aux, self.n_vir);
        let partners = match along {
            Along::Integrals(p) => Some(p),
            Along::Rows | Along::Amplitudes => None,
        };
        // The terms holding no t2, off along t2.
        let fixed = !matches!(along, Along::Amplitudes);
        let (k, n_gpus) = share;
        let (t2, u) = amplitudes;
        let (l1, l2) = lambda;
        let (g, oo, ov, vo) = integrals;
        let (f_ov, fp_oo, fp_vv) = fock;
        let mine: Vec<_> = (self.tasks())
            .filter(|&(p, _)| p % n_gpus == k)
            .map(|(_, block)| block)
            .collect();
        if mine.is_empty() {
            return Ok(staging);
        }
        // A bilinear term's first factor: its partner for the tangent,
        // the block itself otherwise.
        let (oo1, ov1, vo1) = match partners {
            Some(p) => (p.oo_x, p.ov_x, p.vo_x),
            None => (
                part(oo, 0, oo.len()),
                part(ov, 0, ov.len()),
                part(vo, 0, vo.len()),
            ),
        };
        let [
            l_fv,
            l_fo,
            l_xb,
            l_yb,
            l_wb,
            l_zb,
            l_vb,
            l_w,
            l_x,
            l_y,
            l_u,
            l_vv,
            l_zbx,
            l_vbx,
            l_vvx,
            _,
        ] = self.parts();
        let (mut fv, mut rest) = split_at_mut(scratch, l_fv);
        let (mut fo, mut rest) = split_at_mut(&mut rest, l_fo);
        let (mut xb, mut rest) = split_at_mut(&mut rest, l_xb);
        let (mut yb, mut rest) = split_at_mut(&mut rest, l_yb);
        let (mut wb, mut rest) = split_at_mut(&mut rest, l_wb);
        let (mut zb, mut rest) = split_at_mut(&mut rest, l_zb);
        let (mut vb, mut rest) = split_at_mut(&mut rest, l_vb);
        let (mut wk, mut rest) = split_at_mut(&mut rest, l_w);
        let (mut x, mut rest) = split_at_mut(&mut rest, l_x);
        let (mut y, mut rest) = split_at_mut(&mut rest, l_y);
        let (mut ub, mut rest) = split_at_mut(&mut rest, l_u);
        let (mut vv_d, mut rest) = split_at_mut(&mut rest, l_vv);
        let (mut zbx, mut rest) = split_at_mut(&mut rest, l_zbx);
        let (mut vbx, mut rest) = split_at_mut(&mut rest, l_vbx);
        let (mut vvx_d, mut cs) = split_at_mut(&mut rest, l_vvx);
        let (mut s, _) = split_at_mut(out, self.amplitudes());
        let run = v * q;
        let nv = self.vir_width;
        let mut staging = Ring::Home(staging);
        // Rows A `(a0, na)` of `B̃_vv`, and for the tangent of `B̃ˣ_vv`, up
        // into the scratch's heads.
        macro_rules! rows {
            ($a0:expr, $na:expr) => {
                for (slab, dst) in
                    std::iter::once((vv, &mut vv_d)).chain(partners.map(|p| (p.vv_x, &mut vvx_d)))
                {
                    let dst = &mut part_mut(dst, 0, run * $na);
                    let src = &slab[run * $a0..][..run * $na];
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                }
            };
        }

        // The adjoints, whole, once a share.
        let [fb_vv, fb_oo, xb1, xb2, ybs, wbs, vbs, _] = self.setup_specs((0, nv));
        on(gpu, 2.0, &fb_vv, (l2, t2), 0.0, &mut fv, &mut cs)?;
        on(gpu, -2.0, &fb_oo, (l2, t2), 0.0, &mut fo, &mut cs)?;
        on(gpu, -1.0, &xb1, (l2, t2), 0.0, &mut xb, &mut cs)?;
        on(gpu, -2.0, &xb2, (l2, t2), 1.0, &mut xb, &mut cs)?;
        on(gpu, 1.0, &ybs, (l2, u), 0.0, &mut yb, &mut cs)?;
        on(gpu, 1.0, &wbs, (l2, t2), 0.0, &mut wb, &mut cs)?;
        if fixed {
            on(gpu, 1.0, &vbs, (oo, l1), 0.0, &mut vb, &mut cs)?;
        }
        if partners.is_some() {
            on(gpu, 1.0, &vbs, (&oo1, l1), 0.0, &mut vbx, &mut cs)?;
        }
        if fixed && self.resident() {
            rows!(0, v);
        }
        for a0 in (0..v).step_by(nv).filter(|_| fixed) {
            let na = nv.min(v - a0);
            if !self.resident() {
                rows!(a0, na);
            }
            let zbs = &self.setup_specs((a0, na))[7];
            let beta = if a0 == 0 { 0.0 } else { 1.0 };
            on(gpu, 1.0, zbs, (l1, &vv_d), beta, &mut zb, &mut cs)?;
            if partners.is_some() {
                on(gpu, 1.0, zbs, (l1, &vvx_d), beta, &mut zbx, &mut cs)?;
            }
        }

        for (k0, nk) in mine {
            // X's (ki|ac)~ by virtual block, then Y = 2 (ai|kc)~ − (ki|ac)~
            // + ½ Σ_ld u_il^ad L_ldkc and X = (ki|ac)~ − ½ Σ_ld t_li^ad
            // (kd|lc), for k in K.
            for a0 in (0..v).step_by(nv).filter(|_| fixed) {
                let na = nv.min(v - a0);
                if !self.resident() {
                    rows!(a0, na);
                }
                let kiac = &self.task_specs((k0, nk), (a0, na))[0];
                on(gpu, 1.0, kiac, (&oo1, &vv_d), 0.0, &mut x, &mut cs)?;
                if partners.is_some() {
                    on(gpu, 1.0, kiac, (oo, &vvx_d), 1.0, &mut x, &mut cs)?;
                }
            }
            let [
                _,
                x2,
                y1,
                y2,
                y3,
                w1,
                w2,
                tw,
                twb,
                tx1,
                tx2,
                txb,
                tfv,
                tfo,
                uz,
                uv,
                uf,
                uy,
                uyb1,
                uyb2,
                ufv,
                ufo,
            ] = self.task_specs((k0, nk), (0, nv));
            let xy = Block::whole(&[nk, self.n_act, v, v]);
            // Along t2 each of X, Y and W starts at its first term in t2.
            let on_fixed = if fixed { 1.0 } else { 0.0 };
            if fixed {
                permute(gpu, -1.0, (&x, &xy), 0.0, (&mut y, &xy))?;
            }
            on(gpu, -0.5, &x2, (t2, g), on_fixed, &mut x, &mut cs)?;
            if fixed {
                on(gpu, 2.0, &y1, (&vo1, ov), 1.0, &mut y, &mut cs)?;
            }
            if let Some(p) = partners {
                on(gpu, 2.0, &y1, (vo, &p.ov_x), 1.0, &mut y, &mut cs)?;
            }
            on(gpu, 1.0, &y2, (u, g), on_fixed, &mut y, &mut cs)?;
            on(gpu, -0.5, &y3, (u, g), 1.0, &mut y, &mut cs)?;
            if fixed {
                on(gpu, 1.0, &w1, (&oo1, oo), 0.0, &mut wk, &mut cs)?;
            }
            if let Some(p) = partners {
                on(gpu, 1.0, &w1, (oo, &p.oo_x), 1.0, &mut wk, &mut cs)?;
            }
            on(gpu, 1.0, &w2, (g, t2), on_fixed, &mut wk, &mut cs)?;

            // ½ t̄ into Ŝ^Λ's rows K.
            on(gpu, 0.5, &tw, (&wk, l2), 0.0, &mut s, &mut cs)?;
            on(gpu, 0.5, &twb, (&wb, g), 1.0, &mut s, &mut cs)?;
            on(gpu, -0.5, &tx1, (&x, l2), 1.0, &mut s, &mut cs)?;
            on(gpu, -1.0, &tx2, (&x, l2), 1.0, &mut s, &mut cs)?;
            on(gpu, -0.25, &txb, (&xb, g), 1.0, &mut s, &mut cs)?;
            on(gpu, 1.0, &tfv, (l2, fp_vv), 1.0, &mut s, &mut cs)?;
            on(gpu, -1.0, &tfo, (l2, fp_oo), 1.0, &mut s, &mut cs)?;

            // ū's rows K, then Ŝ^Λ += ū − ½ ūᵀ; (ia|jb), E's term, off
            // in the homogeneous phase.
            // Rows K of an amplitude-shaped tensor, Ŝ^Λ's and (ia|jb)'s.
            let rows = tw.3;
            if fixed {
                let energy = if self.homogeneous { 0.0 } else { 1.0 };
                permute(gpu, energy, (g, &rows), 0.0, (&mut ub, &xy))?;
                on(gpu, 1.0, &uz, (&ov1, &zb), 1.0, &mut ub, &mut cs)?;
                if partners.is_some() {
                    on(gpu, 1.0, &uz, (ov, &zbx), 1.0, &mut ub, &mut cs)?;
                }
                match partners {
                    Some(p) => {
                        on(gpu, -1.0, &uv, (&vbx, ov), 1.0, &mut ub, &mut cs)?;
                        on(gpu, -1.0, &uv, (&vb, &p.ov_x), 1.0, &mut ub, &mut cs)?;
                    }
                    None => on(gpu, -1.0, &uv, (&vb, ov), 1.0, &mut ub, &mut cs)?,
                }
                on(gpu, 1.0, &uf, (l1, f_ov), 1.0, &mut ub, &mut cs)?;
            }
            on(gpu, 1.0, &uy, (&y, l2), on_fixed, &mut ub, &mut cs)?;
            on(gpu, 1.0, &uyb1, (&yb, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, -0.5, &uyb2, (&yb, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, -1.0, &ufv, (&fv, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, 1.0, &ufo, (&fo, g), 1.0, &mut ub, &mut cs)?;
            permute(gpu, 1.0, (&ub, &xy), 1.0, (&mut s, &rows))?;
            permute(
                gpu,
                -0.5,
                (&ub, &xy.permuted(&[0, 1, 3, 2])),
                1.0,
                (&mut s, &rows),
            )?;
        }
        staging.home()
    }

    /// Every task's rows of `Ŝ^Λ` into `out`, [`out_len`](LambdaPhase::out_len)
    /// on the host, each from the result of the GPU that ran it:
    /// `shares[k]` is what GPU `k`'s [`run_share`](LambdaPhase::run_share)
    /// left in its `out`, read back, of a phase dealt over `shares.len()`
    /// GPUs. Every element of `out`'s `Ŝ^Λ` is written; its Λ1 part is
    /// not touched.
    #[debug_requires(lt!(0, shares.len()), "a GPU's share at least")]
    #[debug_requires(
        eq!(out.len(), self.out_len()) && shares.iter().all(|s| s.as_ref().len() == out.len()),
        "out and every share are the phase's result"
    )]
    pub fn gather<S: AsRef<[f64]>>(&self, shares: &[S], out: &mut [f64]) {
        let row = self.n_act * self.n_vir * self.n_vir;
        for (p, (k0, nk)) in self.tasks() {
            let from = shares[p % shares.len()].as_ref();
            let (at, len) = (row * k0, row * nk);
            out[at..at + len].copy_from_slice(&from[at..at + len]);
        }
    }

    /// The rows of `Ŝ^Λ` of every GPU's tasks but gpu0's, of a deal over
    /// `n`, from `from` into `out` on gpu0, each a device copy: `from`
    /// holds them where [`gather`](LambdaPhase::gather) puts them, and
    /// `out` is what gpu0's [`run_share`](LambdaPhase::run_share) left,
    /// whose own rows stay. Every row of `out`'s `Ŝ^Λ` is then one task's;
    /// its Λ1 part is not touched. Enqueue-only; one GPU's deal copies
    /// nothing.
    ///
    /// # Errors
    /// A copy's failure.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(from.len(), self.out_len()) && eq!(out.len(), self.out_len()),
        "from and out are the phase's result"
    )]
    pub fn gather_rest(
        &self,
        gpu: &GpuResources,
        n: usize,
        from: &impl DeviceSlice<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let row = self.n_act * self.n_vir * self.n_vir;
        for (p, (k0, nk)) in self.tasks() {
            if p % n == 0 {
                continue;
            }
            let (at, len) = (row * k0, row * nk);
            (gpu.stream()).copy_device(&mut part_mut(out, at, len), &part(from, at, len))?;
        }
        Ok(())
    }
}

/// `out = alpha · Σ a·b + beta · out` by the contraction `spec` over the
/// operand slices `a` and `b`, into `out`, with the contractions' scratch.
fn on(
    gpu: &GpuResources,
    alpha: f64,
    (spec, block_a, block_b, block_out): &Spec,
    (a, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    beta: f64,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    contract(
        gpu,
        alpha,
        spec,
        (a, block_a),
        (b, block_b),
        beta,
        (out, block_out),
        scratch,
    )
}
