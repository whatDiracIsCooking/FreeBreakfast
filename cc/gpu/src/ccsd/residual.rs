//! Holds the residual phase of the closed-shell DF-CCSD amplitude equations
//! (`docs/ccsd.md`, "The phases").
//!
//! It forms every term of the `t1` and `t2` residuals but the
//! particle-particle ladder, a task a block of active occupied orbitals
//! ([`ResidualPhase`]); gpu0's gather of the tasks' rows and its sum with the
//! ladder's ([`ResidualPhase::gather_rest`], [`ResidualPhase::sum`]); and on
//! gpu0 the start, the Jacobi update, `u`, Φ and the energy. Written from the
//! safe wrappers alone: the contraction, the permute-add and the divisions of
//! this crate.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::chunk_ranges;
use fb_core::{le, lt};
#[cfg(doc)]
use fb_recipes::einsum::contract;
use fb_recipes::einsum::{Block, most_bytes};

#[cfg(doc)]
use crate::ccsd::Vv;

mod gather;
mod gpu0;
mod task;

pub use gpu0::Energies;
pub use task::Operands;

/// Holds the cut of the residual phase of a closed-shell DF-CCSD turn on one
/// GPU.
///
/// It is cut from the device bytes its caller grants beside the resident
/// tensors: the occupied block width, and how many virtual rows of `B̃_vv` it
/// holds at once.
///
/// A task is a block I of `width` active occupied orbitals, the last one
/// ragged. It forms, for its own i alone, the intermediates of
/// `docs/ccsd.md`, "The residuals": `Z_Q,id`, `(ki|lc)~`, `W_klij`,
/// `X_kiac`, `Y_aikc` (with C2's second term in its mirrored form, so X's
/// column i is all a row needs) and the dressed integrals they take, each
/// by the pairwise [`contract`]ion, and writes Ŝ's rows I and `Ω_i^a`'s
/// rows I once:
///
/// ```text
/// Ω_i^a   = A1 + B1 + C1 + D1
/// Ŝ_ij^ab = ½ ((ai|bj)~ + B2) + C2 + D2 + E2
/// ```
///
/// The ladder is not here (`docs/ccsd.md`, "The phases"), and the
/// symmetrization is gpu0's ([`sum`](ResidualPhase::sum)).
///
/// `B̃_vv` comes from its host slab ([`Vv::Host`]) through a pinned
/// staging buffer into the phase's own scratch. **Resident** when the
/// grant holds it whole beside a block of one orbital: uploaded once a
/// share, at the widest block that fits. **Streamed** otherwise: a block
/// of [`vir_width`](ResidualPhase::vir_width) virtual rows at a time, once
/// a task, at the widest occupied block that fits beside one virtual row,
/// then the widest virtual block beside it. **In place**
/// ([`in_place`](ResidualPhase::in_place)), the caller holds `B̃_vv` on
/// the device ([`Vv::Device`]) and the scratch none of it: nothing goes
/// up. Every other operand is the caller's, resident on the device.
///
/// **Over several GPUs** the tasks are dealt in the walk's order, I
/// ascending: task `p` is GPU `p mod n`'s ([`run_share`]). One phase
/// serves them all, cut from the smallest grant any GPU has. Each slice of
/// the result is written by one task, and [`gather`] takes it from the GPU
/// that ran it, so the result does not depend on the GPU count.
///
/// The same scratch serves gpu0's calls after the phase: the start
/// ([`start`]), the update ([`update`]), `u` ([`form_u`]), Φ ([`phi`]) and
/// the energy ([`energy`]); [`device_len`](ResidualPhase::device_len) is
/// the larger of the task's and theirs.
///
/// [`run_share`]: ResidualPhase::run_share
/// [`gather`]: ResidualPhase::gather
/// [`start`]: ResidualPhase::start
/// [`update`]: ResidualPhase::update
/// [`form_u`]: ResidualPhase::form_u
/// [`phi`]: ResidualPhase::phi
/// [`energy`]: ResidualPhase::energy
///
/// ```
/// use fb_cc::ccsd::residual::ResidualPhase;
///
/// // 120 aux functions, 4 active occupied orbitals, 20 virtuals.
/// let (q, o, v) = (120, 4, 20);
/// // Everything fits: B̃_vv resident, one task.
/// let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == o && phase.vir_width() == v);
/// // The least: one occupied orbital a task, one virtual row at a time.
/// let least = ResidualPhase::bytes(q, o, v, 1, 1);
/// let phase = ResidualPhase::new(q, o, v, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1 && phase.vir_width() == 1);
/// assert_eq!(8 * phase.device_len(), least);
/// // A byte under it is refused, naming the bytes.
/// let refused = ResidualPhase::new(q, o, v, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&least.to_string()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualPhase {
    n_aux: usize,
    n_act: usize,
    n_vir: usize,
    width: usize,
    vir_width: usize,
}

/// A contraction of a task or of gpu0's calls: its spec, its two operands'
/// blocks and its target's, as [`contract`] takes them.
pub(super) type Spec = (&'static str, Block, Block, Block);

/// A run of consecutive orbitals: a task's block of active occupied ones, or
/// a virtual block of `B̃_vv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Orbitals {
    /// Its first orbital.
    pub(crate) first: usize,
    /// How many it holds.
    pub(crate) count: usize,
}

impl ResidualPhase {
    /// The device bytes a phase of blocks of `width` occupied orbitals
    /// and `vir_width` virtual rows of `B̃_vv` takes, its
    /// [`device_len`](ResidualPhase::device_len) in bytes, `vir_width`
    /// `n_vir` being the resident regime and 0 the
    /// [in-place](ResidualPhase::in_place) one, which holds no row;
    /// `usize::MAX` past a `usize` or past the gemm's 32-bit extents. At
    /// widths of one it is the least the phase runs at.
    #[debug_requires(
        lt!(0, width) && le!(width, n_act) && le!(vir_width, n_vir),
        "the widths are of one orbital to every orbital, the virtual one of none to every one"
    )]
    #[must_use]
    pub fn bytes(
        n_aux: usize,
        n_act: usize,
        n_vir: usize,
        width: usize,
        vir_width: usize,
    ) -> usize {
        Self {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
        }
        .device_len()
        .saturating_mul(size_of::<f64>())
    }

    /// The phase over `n_act` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of device
    /// scratch beside the resident tensors: `B̃_vv` resident at the widest
    /// occupied block that fits it whole, else streamed at the widest
    /// block that fits beside one virtual row, and then the widest virtual
    /// block beside that.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under the least,
    /// [`bytes`](ResidualPhase::bytes) at widths of one, naming both.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn new(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let fits = |w, nv| Self::bytes(n_aux, n_act, n_vir, w, nv) <= device_bytes;
        // Top down, not budget::widest_in: it rests on no monotone fit.
        let widest = |top: usize, fits: &dyn Fn(usize) -> bool| (1..=top).rev().find(|&w| fits(w));
        let phase = |width, vir_width| Self {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
        };
        if let Some(w) = widest(n_act, &|w| fits(w, n_vir)) {
            return Ok(phase(w, n_vir));
        }
        if let Some(w) = widest(n_act, &|w| fits(w, 1)) {
            let nv = widest(n_vir, &|nv| fits(w, nv)).unwrap_or(1);
            return Ok(phase(w, nv));
        }
        Err(Error::config(format!(
            "the CCSD residual phase takes at least {} bytes of each GPU beside the resident \
             tensors, over the {device_bytes} granted",
            Self::bytes(n_aux, n_act, n_vir, 1, 1)
        )))
    }

    /// The phase that reads the caller's `B̃_vv` on the device in place
    /// ([`Vv::Device`]), within `device_bytes` of device scratch beside it
    /// and the resident tensors: the widest occupied block that fits, its
    /// least [`bytes`](ResidualPhase::bytes) at widths of one and 0.
    ///
    /// ```
    /// use fb_cc::ccsd::residual::ResidualPhase;
    ///
    /// let (q, o, v) = (120, 4, 20);
    /// let least = ResidualPhase::bytes(q, o, v, 1, 0);
    /// let phase = ResidualPhase::in_place(q, o, v, least).unwrap();
    /// assert!(phase.resident() && phase.width() == 1 && phase.vir_width() == 0);
    /// assert!(ResidualPhase::in_place(q, o, v, least - 1).is_err());
    /// // B̃_vv is under the resident regime's bytes and none of the in-place one's.
    /// assert!(least + 8 * q * v * v >= ResidualPhase::bytes(q, o, v, 1, v));
    /// ```
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under that least, naming both.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn in_place(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let fits = |w| Self::bytes(n_aux, n_act, n_vir, w, 0) <= device_bytes;
        let width = (1..=n_act).rev().find(|&w| fits(w)).ok_or_else(|| {
            Error::config(format!(
                "the CCSD residual phase takes at least {} bytes of each GPU beside the resident \
                 tensors and B_vv, over the {device_bytes} granted",
                Self::bytes(n_aux, n_act, n_vir, 1, 0)
            ))
        })?;
        Ok(Self {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width: 0,
        })
    }

    /// The active occupied orbitals a task's block holds.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The virtual rows of `B̃_vv` the scratch holds at once: all of them
    /// when resident, none in place.
    #[must_use]
    pub fn vir_width(&self) -> usize {
        self.vir_width
    }

    /// Whether `B̃_vv` is held whole on the device, in the scratch,
    /// uploaded once a share, or [in place](ResidualPhase::in_place);
    /// otherwise a virtual block at a time, once a task.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.vir_width == self.n_vir || self.vir_width == 0
    }

    /// The virtual rows a contraction over `B̃_vv` reads at once: every
    /// one in place.
    fn vir_block(&self) -> usize {
        if self.vir_width == 0 {
            self.n_vir
        } else {
            self.vir_width
        }
    }

    /// The doubles of the task's scratch, in the order
    /// [`run_share`](ResidualPhase::run_share) cuts it: `Z`, `(ki|lc)~`,
    /// `W`, `X`, `Y`, the rows of `B̃_vv`, and the contractions' scratch.
    /// Saturating.
    fn parts(&self) -> [usize; 7] {
        let (q, o, v, w, nv) = (
            self.n_aux,
            self.n_act,
            self.n_vir,
            self.width,
            self.vir_width,
        );
        let product = |xs: &[usize]| xs.iter().fold(1usize, |n, &x| n.saturating_mul(x));
        let block = |count| Orbitals { first: 0, count };
        let specs = self.task_specs(block(w), block(self.vir_block()));
        [
            product(&[w, v, q]),
            product(&[w, o, o, v]),
            product(&[o, o, w, o]),
            product(&[w, o, v, v]),
            product(&[w, o, v, v]),
            product(&[nv, v, q]),
            scratch(&specs),
        ]
    }

    /// The device scratch, in doubles, the phase takes: the larger of a
    /// task's and of gpu0's calls after it, so eight times it is the bytes
    /// the phase uses of its grant.
    #[must_use]
    pub fn device_len(&self) -> usize {
        let task = self
            .parts()
            .iter()
            .fold(0usize, |n, &x| n.saturating_add(x));
        let [g, tau, e1, e2, phi_vv, phi_oo] = self.update_specs();
        let energy = scratch(&[tau, e1, e2]).saturating_add(self.amplitudes());
        task.max(energy).max(scratch(&[g, phi_vv, phi_oo]))
    }

    /// The pinned staging [`run_share`](ResidualPhase::run_share) takes,
    /// in doubles: [`vir_width`](ResidualPhase::vir_width) virtual rows of
    /// `B̃_vv`, `n_aux × n_vir` each.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.vir_width * self.n_vir * self.n_aux
    }

    /// The doubles of a share's result, and of [`omega`](ResidualPhase::omega)'s:
    /// the doubles' residual, `n_act² n_vir²`, then the singles',
    /// `n_act n_vir`.
    #[must_use]
    pub fn out_len(&self) -> usize {
        self.amplitudes() + self.n_act * self.n_vir
    }

    /// `n_act² n_vir²`, the doubles' amplitudes.
    fn amplitudes(&self) -> usize {
        let ov = self.n_act * self.n_vir;
        ov * ov
    }

    /// The tasks, I ascending, each with its index in that order, the one
    /// a deal goes by, and its block's first orbital and width: one walk
    /// for [`run_share`](ResidualPhase::run_share) and
    /// [`gather`](ResidualPhase::gather).
    fn tasks(&self) -> impl Iterator<Item = (usize, Orbitals)> {
        chunk_ranges(0..self.n_act, self.width)
            .map(|block| Orbitals {
                first: block.start,
                count: block.len(),
            })
            .enumerate()
    }

    /// The contractions of the task over block I `(i0, ni)`, two of them
    /// over the virtual block A `(a0, na)` of `B̃_vv`, in the order
    /// [`run_share`](ResidualPhase::run_share) runs them. Each block's
    /// slice is named beside it.
    fn task_specs(&self, occupied: Orbitals, virtuals: Orbitals) -> [Spec; 19] {
        let (i0, ni, a0, na) = (
            occupied.first,
            occupied.count,
            virtuals.first,
            virtuals.count,
        );
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let t4 = [o, o, v, v];
        let whole = Block::whole;
        // Rows I of an amplitude-shaped tensor, and its columns I.
        let rows = Block::of(&t4, &[i0, 0, 0, 0], &[ni, o, v, v]);
        let cols = Block::of(&t4, &[0, i0, 0, 0], &[o, ni, v, v]);
        // Rows I of Ω_i^a, of B̃_oo and of B̃_vo.
        let r1 = Block::of(&[o, v], &[i0, 0], &[ni, v]);
        let oo_i = Block::of(&[o, o, q], &[i0, 0, 0], &[ni, o, q]);
        let vo_i = Block::of(&[o, v, q], &[i0, 0, 0], &[ni, v, q]);
        // The virtual block A of B̃_vv as the scratch holds it.
        let vv_a = if self.resident() {
            Block::of(&[v, v, q], &[a0, 0, 0], &[na, v, q])
        } else {
            whole(&[na, v, q])
        };
        let (ov, z, tk, wk) = (
            whole(&[o, v, q]),
            whole(&[ni, v, q]),
            whole(&[ni, o, o, v]),
            whole(&[o, o, ni, o]),
        );
        let xy = whole(&[ni, o, v, v]);
        [
            // C1: u rows I, F̃_ov → Ω rows I.
            ("ikac,kc->ia", rows, whole(&[o, v]), r1),
            // (ki|lc)~: B_ov, B̃_oo rows I → T.
            ("lcQ,ikQ->iklc", ov, oo_i, tk),
            // B1: T, u → Ω rows I.
            ("iklc,klac->ia", tk, whole(&t4), r1),
            // Z: u columns I, B_ov → Z.
            ("kicd,kcQ->idQ", cols, ov, z),
            // A1: B̃_vv block A, Z → Ω rows I, columns A.
            (
                "adQ,idQ->ia",
                vv_a,
                z,
                Block::of(&[o, v], &[i0, a0], &[ni, na]),
            ),
            // (ki|ac)~: B̃_vv block A, B̃_oo rows I → X columns A.
            (
                "acQ,ikQ->ikac",
                vv_a,
                oo_i,
                Block::of(&[ni, o, v, v], &[0, 0, a0, 0], &[ni, o, na, v]),
            ),
            // X: t2 columns I, (ia|jb) → X.
            ("liad,lkcd->ikac", cols, whole(&t4), xy),
            // (ai|kc)~: B̃_vo rows I, B_ov → Y.
            ("iaQ,kcQ->ikac", vo_i, ov, xy),
            // Y's L: u rows I, (ia|jb) twice → Y.
            ("ilad,lkdc->ikac", rows, whole(&t4), xy),
            ("ilad,lkcd->ikac", rows, whole(&t4), xy),
            // (ai|bj)~: B̃_vo rows I, B̃_vo → Ŝ rows I.
            ("iaQ,jbQ->ijab", vo_i, whole(&[o, v, q]), rows),
            // W: B̃_oo rows I, B̃_oo; (ia|jb), t2 rows I → W.
            ("ikQ,jlQ->klij", oo_i, whole(&[o, o, q]), wk),
            ("klcd,ijcd->klij", whole(&t4), rows, wk),
            // B2: W, t2 → Ŝ rows I.
            ("klij,klab->ijab", wk, whole(&t4), rows),
            // C2: X, t2 → Ŝ rows I, twice.
            ("ikac,kjbc->ijab", xy, whole(&t4), rows),
            ("ikbc,kjac->ijab", xy, whole(&t4), rows),
            // D2: Y, u → Ŝ rows I.
            ("ikac,jkbc->ijab", xy, whole(&t4), rows),
            // E2: t2 rows I, F′_vv; t2 rows I, F′_oo → Ŝ rows I.
            ("ijac,bc->ijab", rows, whole(&[v, v]), rows),
            ("ikab,kj->ijab", rows, whole(&[o, o]), rows),
        ]
    }

    /// gpu0's contractions: `(ia|jb)` from `B_ov`; τ's `t1 t1`; the
    /// energy's two sums; Φ_bc and Φ_kj.
    fn update_specs(&self) -> [Spec; 6] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let whole = Block::whole;
        let (t4, ov) = (whole(&[o, o, v, v]), whole(&[o, v]));
        let b_ov = whole(&[o, v, q]);
        [
            ("iaQ,jbQ->ijab", b_ov, b_ov, t4),
            ("ia,jb->ijab", ov, ov, t4),
            ("ijab,ijab->", t4, t4, whole(&[])),
            ("ijab,ijba->", t4, t4, whole(&[])),
            ("klbd,klcd->bc", t4, t4, whole(&[v, v])),
            ("ljcd,kldc->kj", t4, t4, whole(&[o, o])),
        ]
    }
}

/// [`most_bytes`] over the contractions, in doubles: `usize::MAX` for
/// one it refuses, so no grant holds it.
pub(crate) fn scratch(specs: &[Spec]) -> usize {
    most_bytes(specs.iter().map(|(spec, a, b, out)| (*spec, a, b, out)))
        .map_or(usize::MAX, |n| n / size_of::<f64>())
}
