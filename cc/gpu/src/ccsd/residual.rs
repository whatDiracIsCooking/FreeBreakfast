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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Ring, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes, permute};
use fb_recipes::{divide_t1, divide_t2};

use crate::ccsd::Vv;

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
        ResidualPhase {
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
        let phase = |width, vir_width| ResidualPhase {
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
        Ok(ResidualPhase {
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
        let specs = self.task_specs((0, w), (0, self.vir_block()));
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
    fn tasks(&self) -> impl Iterator<Item = (usize, (usize, usize))> {
        chunk_ranges(0..self.n_act, self.width)
            .map(|block| (block.start, block.len()))
            .enumerate()
    }

    /// The contractions of the task over block I `(i0, ni)`, two of them
    /// over the virtual block A `(a0, na)` of `B̃_vv`, in the order
    /// [`run_share`](ResidualPhase::run_share) runs them. Each block's
    /// slice is named beside it.
    fn task_specs(&self, (i0, ni): (usize, usize), (a0, na): (usize, usize)) -> [Spec; 19] {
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

    /// Enqueue one GPU's share of the phase on `gpu`'s stream: `share` is
    /// `(k, n)`, GPU `k` of the `n` the phase is dealt over, and its tasks
    /// are those whose index, I ascending, is `k mod n`. Each writes its
    /// rows I of `out`: Ŝ's, `out[(i, j, a, b)]` at
    /// `b + v (a + v (j + o i))`, then the singles' residual's,
    /// `Ω_i^a` at `o² v² + a + v i`. Nothing else of `out` is written, and
    /// nothing comes down: the caller downloads each GPU's `out` and
    /// [`gather`](ResidualPhase::gather)s them.
    ///
    /// The operands, each on this GPU, in `docs/ccsd.md`'s layouts
    /// ("Conventions", "The phases"):
    ///
    /// - `amplitudes`: `t2` and `u = 2 t2 − t2ᵀ` (the virtual pair
    ///   exchanged), `o × o × v × v`, `t2[i, j, a, b] = t_ij^ab`.
    /// - `integrals`: the undressed `(ia|jb)`, `o × o × v × v` with
    ///   `(ia|jb)` at `[i, j, a, b]`; then the slabs `B̃_oo`, `B̃_Q,ki` at
    ///   `Q + n_aux (k + o i)`; `B_ov`, `B_Q,ia` at `Q + n_aux (a + v i)`;
    ///   and `B̃_vo`, `B̃_Q,ai` at `Q + n_aux (a + v i)`.
    /// - `fock`: `F̃_ov` (`o × v`), `F̃_vo` (`v × o`), `F′_oo = F̃_oo + Φ_oo`
    ///   (`o × o`, `[k, j]`) and `F′_vv = F̃_vv − Φ_vv` (`v × v`, `[b, c]`),
    ///   row-major.
    ///
    /// `vv` is `B̃_vv` ([`Vv`]), `B̃_Q,ac` at `Q + n_aux (c + v a)`: on the
    /// device for a phase cut [`in_place`](ResidualPhase::in_place), read
    /// where it is; otherwise its host slab, which the share uploads into
    /// `scratch` through `staging` on `ring`,
    /// forked from the GPU's stream behind what last read the rows and
    /// joined back into it before the next contraction; the host waits on
    /// one copy before it rewrites the staging, and on the last before it
    /// returns it (`docs/gpu_layer.md`, "The runtime"). `scratch` is
    /// [`device_len`](ResidualPhase::device_len) doubles and `staging`
    /// [`staging_len`](ResidualPhase::staging_len); neither's contents on
    /// entry are read.
    ///
    /// # Errors
    /// A contraction's, a permute's or an upload's failure, or a fault a
    /// wait on the staging's copy surfaces; the staging is then leaked,
    /// since a copy of it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(vv.len(), self.n_vir * self.n_vir * self.n_aux)
            && eq!(vv.on_device(), self.vir_width == 0),
        "B̃_vv is n_vir × n_vir × n_aux, on the device for a phase cut in place"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.out_len(), out.len()),
        "the scratch, the staging and the result hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one operation list over one set of slots: each term reads the intermediates before it"
    )]
    pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        vv: Vv<'_>,
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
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
            &impl DeviceSlice<f64>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let (k, n_gpus) = share;
        let (t2, u) = amplitudes;
        let (g, oo, ov, vo) = integrals;
        let (f_ov, f_vo, fp_oo, fp_vv) = fock;
        let [lz, lt, lw, lx, ly, lvv, _] = self.parts();
        let (mut z, mut rest) = split_at_mut(scratch, lz);
        let (mut tk, mut rest) = split_at_mut(&mut rest, lt);
        let (mut wk, mut rest) = split_at_mut(&mut rest, lw);
        let (mut x, mut rest) = split_at_mut(&mut rest, lx);
        let (mut y, mut rest) = split_at_mut(&mut rest, ly);
        let (mut vv_d, mut cs) = split_at_mut(&mut rest, lvv);
        let (mut s, mut r1) = split_at_mut(out, self.amplitudes());
        let run = v * q;
        let (host, nv) = match vv {
            Vv::Host(host) => (host, self.vir_width),
            Vv::Device(_) => (&[][..], v),
        };
        let mut staging = Ring::Home(staging);
        let mut first = true;
        for (_, (i0, ni)) in self.tasks().filter(|&(p, _)| p % n_gpus == k) {
            if self.vir_width == v && first {
                let dst = &mut part_mut(&mut vv_d, 0, run * v);
                staging = Ring::upload(gpu.stream(), ring, staging.fill(host)?, dst, true)?;
            }
            first = false;
            let [
                c1,
                tki,
                b1,
                zi,
                _,
                _,
                xi,
                yai,
                y1,
                y2,
                sai,
                w1,
                w2,
                b2,
                c2a,
                c2b,
                d2,
                e2a,
                e2b,
            ] = self.task_specs((i0, ni), (0, nv));

            // The singles: D1, C1, B1, then A1 beside (ki|ac)~ by virtual
            // block.
            let d1 = Block::of(&[v, o], &[0, i0], &[v, ni]).permuted(&[1, 0]);
            permute(gpu, 1.0, (f_vo, &d1), 0.0, (&mut r1, &c1.3))?;
            contract(
                gpu,
                1.0,
                c1.0,
                (u, &c1.1),
                (f_ov, &c1.2),
                1.0,
                (&mut r1, &c1.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                tki.0,
                (ov, &tki.1),
                (oo, &tki.2),
                0.0,
                (&mut tk, &tki.3),
                &mut cs,
            )?;
            contract(
                gpu,
                -1.0,
                b1.0,
                (&tk, &b1.1),
                (u, &b1.2),
                1.0,
                (&mut r1, &b1.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                zi.0,
                (u, &zi.1),
                (ov, &zi.2),
                0.0,
                (&mut z, &zi.3),
                &mut cs,
            )?;
            for a0 in (0..v).step_by(nv) {
                let na = nv.min(v - a0);
                if !self.resident() {
                    let dst = &mut part_mut(&mut vv_d, 0, run * na);
                    staging = Ring::upload(
                        gpu.stream(),
                        ring,
                        staging.fill(&host[run * a0..][..run * na])?,
                        dst,
                        true,
                    )?;
                }
                // The rows block A's contractions read: the caller's in
                // place, else the scratch's.
                let rows = match vv {
                    Vv::Device(held) => held,
                    Vv::Host(_) => part(&vv_d, 0, lvv),
                };
                let specs = self.task_specs((i0, ni), (a0, na));
                let [a1, kiac] = [&specs[4], &specs[5]];
                contract(
                    gpu,
                    1.0,
                    a1.0,
                    (&rows, &a1.1),
                    (&z, &a1.2),
                    1.0,
                    (&mut r1, &a1.3),
                    &mut cs,
                )?;
                contract(
                    gpu,
                    1.0,
                    kiac.0,
                    (&rows, &kiac.1),
                    (oo, &kiac.2),
                    0.0,
                    (&mut x, &kiac.3),
                    &mut cs,
                )?;
            }

            // Y = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc, and
            // X = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc), for i in I.
            let whole_xy = Block::whole(&[ni, o, v, v]);
            permute(gpu, -1.0, (&x, &whole_xy), 0.0, (&mut y, &whole_xy))?;
            contract(
                gpu,
                -0.5,
                xi.0,
                (t2, &xi.1),
                (g, &xi.2),
                1.0,
                (&mut x, &xi.3),
                &mut cs,
            )?;
            contract(
                gpu,
                2.0,
                yai.0,
                (vo, &yai.1),
                (ov, &yai.2),
                1.0,
                (&mut y, &yai.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                y1.0,
                (u, &y1.1),
                (g, &y1.2),
                1.0,
                (&mut y, &y1.3),
                &mut cs,
            )?;
            contract(
                gpu,
                -0.5,
                y2.0,
                (u, &y2.1),
                (g, &y2.2),
                1.0,
                (&mut y, &y2.3),
                &mut cs,
            )?;

            // Ŝ rows I: ½ (ai|bj)~, ½ B2, C2, D2, E2.
            contract(
                gpu,
                0.5,
                sai.0,
                (vo, &sai.1),
                (vo, &sai.2),
                0.0,
                (&mut s, &sai.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                w1.0,
                (oo, &w1.1),
                (oo, &w1.2),
                0.0,
                (&mut wk, &w1.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                w2.0,
                (g, &w2.1),
                (t2, &w2.2),
                1.0,
                (&mut wk, &w2.3),
                &mut cs,
            )?;
            contract(
                gpu,
                0.5,
                b2.0,
                (&wk, &b2.1),
                (t2, &b2.2),
                1.0,
                (&mut s, &b2.3),
                &mut cs,
            )?;
            contract(
                gpu,
                -0.5,
                c2a.0,
                (&x, &c2a.1),
                (t2, &c2a.2),
                1.0,
                (&mut s, &c2a.3),
                &mut cs,
            )?;
            contract(
                gpu,
                -1.0,
                c2b.0,
                (&x, &c2b.1),
                (t2, &c2b.2),
                1.0,
                (&mut s, &c2b.3),
                &mut cs,
            )?;
            contract(
                gpu,
                0.5,
                d2.0,
                (&y, &d2.1),
                (u, &d2.2),
                1.0,
                (&mut s, &d2.3),
                &mut cs,
            )?;
            contract(
                gpu,
                1.0,
                e2a.0,
                (t2, &e2a.1),
                (fp_vv, &e2a.2),
                1.0,
                (&mut s, &e2a.3),
                &mut cs,
            )?;
            contract(
                gpu,
                -1.0,
                e2b.0,
                (t2, &e2b.1),
                (fp_oo, &e2b.2),
                1.0,
                (&mut s, &e2b.3),
                &mut cs,
            )?;
        }
        staging.home()
    }

    /// Every task's rows into `out`, [`out_len`](ResidualPhase::out_len)
    /// on the host, each from the result of the GPU that ran it:
    /// `shares[k]` is what GPU `k`'s
    /// [`run_share`](ResidualPhase::run_share) left in its `out`, read
    /// back, of a phase dealt over `shares.len()` GPUs. Every element of
    /// `out` is written.
    #[debug_requires(lt!(0, shares.len()), "a GPU's share at least")]
    #[debug_requires(
        eq!(out.len(), self.out_len()) && shares.iter().all(|s| s.as_ref().len() == out.len()),
        "out and every share are the phase's result"
    )]
    pub fn gather<S: AsRef<[f64]>>(&self, shares: &[S], out: &mut [f64]) {
        let (o, v) = (self.n_act, self.n_vir);
        let (row2, row1) = (o * v * v, v);
        let base = self.amplitudes();
        for (p, (i0, ni)) in self.tasks() {
            let from = shares[p % shares.len()].as_ref();
            for (at, len) in [(row2 * i0, row2 * ni), (base + row1 * i0, row1 * ni)] {
                out[at..at + len].copy_from_slice(&from[at..at + len]);
            }
        }
    }

    /// The residuals from the ladder's and this phase's on the host,
    /// laid out as [`out_len`](ResidualPhase::out_len) says: the doubles'
    /// `Ω_ij^ab = Ω^lad_ij^ab + Ŝ_ij^ab + Ŝ_ji^ba`, added in that order an
    /// element (`docs/ccsd.md`, "The phases"), then the singles' `Ω_i^a` as
    /// the phase left it. `ladder` is `Ω^lad`, `o × o × v × v`, and
    /// `residual` this phase's [`gather`](ResidualPhase::gather)ed result.
    #[debug_requires(
        eq!(ladder.len(), self.amplitudes())
            && eq!(residual.len(), self.out_len())
            && eq!(omega.len(), self.out_len()),
        "the ladder is the doubles', the residual and omega the phase's result"
    )]
    pub fn omega(&self, ladder: &[f64], residual: &[f64], omega: &mut [f64]) {
        let (o, v) = (self.n_act, self.n_vir);
        let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let x = at(i, j, a, b);
                        omega[x] = ladder[x] + residual[x] + residual[at(j, i, b, a)];
                    }
                }
            }
        }
        let base = self.amplitudes();
        omega[base..].copy_from_slice(&residual[base..]);
    }

    /// The rows of every GPU's tasks but gpu0's, of a deal over `n`, from
    /// `from` into `out` on gpu0, each a device copy: `from` holds them
    /// where [`gather`](ResidualPhase::gather) puts them, and `out` is
    /// what gpu0's [`run_share`](ResidualPhase::run_share) left, whose own
    /// rows stay. Every row of `out` is then one task's. Enqueue-only;
    /// one GPU's deal copies nothing.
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
        let (o, v) = (self.n_act, self.n_vir);
        let (row2, row1) = (o * v * v, v);
        let base = self.amplitudes();
        for (p, (i0, ni)) in self.tasks() {
            if p % n == 0 {
                continue;
            }
            for (at, len) in [(row2 * i0, row2 * ni), (base + row1 * i0, row1 * ni)] {
                let src = part(from, at, len);
                gpu.stream()
                    .copy_device(&mut part_mut(out, at, len), &src)?;
            }
        }
        Ok(())
    }

    /// [`omega`](ResidualPhase::omega) on `gpu`'s stream: `omega` holds
    /// `Ω^lad` in its head on entry, `o × o × v × v`, and leaves with the
    /// doubles' `Ω_ij^ab = Ω^lad_ij^ab + Ŝ_ij^ab + Ŝ_ji^ba`, added in that
    /// order an element as the host's are, then the singles' `Ω_i^a` as
    /// `residual`, every task's rows of this phase's result, holds them:
    /// the layout [`update`](ResidualPhase::update) reads. Enqueue-only.
    ///
    /// # Errors
    /// A permute's or a copy's failure.
    #[debug_requires(
        eq!(residual.len(), self.out_len()) && eq!(omega.len(), self.out_len()),
        "the residual and omega are the phase's result"
    )]
    pub fn sum(
        &self,
        gpu: &GpuResources,
        residual: &impl DeviceSlice<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v, l2) = (self.n_act, self.n_vir, self.amplitudes());
        let (s, singles) = (part(residual, 0, l2), part(residual, l2, o * v));
        let (mut doubles, mut rest) = split_at_mut(omega, l2);
        let whole = Block::whole(&[o, o, v, v]);
        permute(gpu, 1.0, (&s, &whole), 1.0, (&mut doubles, &whole))?;
        let transposed = whole.permuted(&[1, 0, 3, 2]);
        permute(gpu, 1.0, (&s, &transposed), 1.0, (&mut doubles, &whole))?;
        gpu.stream().copy_device(&mut rest, &singles)
    }

    /// The start on `gpu`'s stream: the undressed `(ia|jb)` from `b_ov`
    /// (`B_Q,ia` at `Q + n_aux (a + v i)`) into `g`, `o × o × v × v`, the
    /// layout [`run_share`](ResidualPhase::run_share) reads; `t1 = 0`; and
    /// the MP2 amplitudes `t2 = (ia|jb) / D_ij^ab` over the active
    /// orbitals' energies. Their energy is [`energy`](ResidualPhase::energy)'s.
    /// Enqueue-only.
    ///
    /// # Errors
    /// A contraction's, a permute's, a zero's or a division's failure.
    #[debug_requires(
        eq!(b_ov.len(), self.n_aux * self.n_act * self.n_vir)
            && eq!(eps_occ.len(), self.n_act)
            && eq!(eps_vir.len(), self.n_vir),
        "B_ov is n_aux × n_act × n_vir, and an energy an active orbital"
    )]
    #[debug_requires(
        eq!(g.len(), self.amplitudes())
            && eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(t2.len(), self.amplitudes())
            && le!(self.device_len(), scratch.len()),
        "the amplitudes and (ia|jb) are whole, the scratch the phase's"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the start's operands and buffers"
    )]
    pub fn start(
        &self,
        gpu: &GpuResources,
        b_ov: &impl DeviceSlice<f64>,
        eps_occ: &impl DeviceSlice<f64>,
        eps_vir: &impl DeviceSlice<f64>,
        g: &mut impl DeviceSliceMut<f64>,
        t1: &mut impl DeviceSliceMut<f64>,
        t2: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let [spec, ..] = self.update_specs();
        contract(
            gpu,
            1.0,
            spec.0,
            (b_ov, &spec.1),
            (b_ov, &spec.2),
            0.0,
            (g, &spec.3),
            scratch,
        )?;
        gpu.stream().zero(t1)?;
        permute(gpu, 1.0, (g, &spec.3), 0.0, (t2, &spec.3))?;
        divide_t2(gpu, eps_occ, eps_vir, t2)
    }

    /// The Jacobi update on `gpu`'s stream: `omega`, laid out as
    /// [`omega`](ResidualPhase::omega) left it and uploaded, divided in
    /// place by the denominators into `[Δt2, Δt1]`, and added into `t1`
    /// and `t2`; `omega` then holds the update, DIIS's error. Enqueue-only.
    ///
    /// # Errors
    /// A division's or a permute's failure.
    #[debug_requires(
        eq!(eps_occ.len(), self.n_act) && eq!(eps_vir.len(), self.n_vir),
        "an energy an active orbital"
    )]
    #[debug_requires(
        eq!(omega.len(), self.out_len())
            && eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(t2.len(), self.amplitudes()),
        "omega is the phase's result, the amplitudes whole"
    )]
    pub fn update(
        &self,
        gpu: &GpuResources,
        eps_occ: &impl DeviceSlice<f64>,
        eps_vir: &impl DeviceSlice<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
        t1: &mut impl DeviceSliceMut<f64>,
        t2: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let (mut d2, mut d1) = split_at_mut(omega, self.amplitudes());
        divide_t2(gpu, eps_occ, eps_vir, &mut d2)?;
        divide_t1(gpu, eps_occ, eps_vir, &mut d1)?;
        let (b2, b1) = (Block::whole(&[o, o, v, v]), Block::whole(&[o, v]));
        permute(gpu, 1.0, (&d2, &b2), 1.0, (t2, &b2))?;
        permute(gpu, 1.0, (&d1, &b1), 1.0, (t1, &b1))
    }

    /// `u = 2 t2 − t2ᵀ`, `u_ij^ab = 2 t_ij^ab − t_ij^ba`, on `gpu`'s
    /// stream. Enqueue-only.
    ///
    /// # Errors
    /// A permute's failure.
    #[debug_requires(
        eq!(t2.len(), self.amplitudes()) && eq!(u.len(), self.amplitudes()),
        "the amplitudes whole"
    )]
    pub fn form_u(
        &self,
        gpu: &GpuResources,
        t2: &impl DeviceSlice<f64>,
        u: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let t4 = Block::whole(&[o, o, v, v]);
        permute(gpu, 2.0, (t2, &t4), 0.0, (u, &t4))?;
        permute(gpu, -1.0, (t2, &t4.permuted(&[0, 1, 3, 2])), 1.0, (u, &t4))
    }

    /// `Φ_bc = Σ_kld u_kl^bd (ld|kc)` into `phi_vv` (`v × v`, `[b, c]`)
    /// and `Φ_kj = Σ_lcd u_lj^cd (kd|lc)` into `phi_oo` (`o × o`,
    /// `[k, j]`), over `g`, the undressed `(ia|jb)` as
    /// [`start`](ResidualPhase::start) left it, on `gpu`'s stream: whole,
    /// once a turn, for the host's `F′ = F̃ ∓ Φ`. Enqueue-only.
    ///
    /// # Errors
    /// A contraction's failure.
    #[debug_requires(
        eq!(g.len(), self.amplitudes())
            && eq!(u.len(), self.amplitudes())
            && eq!(phi_vv.len(), self.n_vir * self.n_vir)
            && eq!(phi_oo.len(), self.n_act * self.n_act)
            && le!(self.device_len(), scratch.len()),
        "(ia|jb) and u whole, Φ's blocks whole, the scratch the phase's"
    )]
    pub fn phi(
        &self,
        gpu: &GpuResources,
        g: &impl DeviceSlice<f64>,
        u: &impl DeviceSlice<f64>,
        phi_vv: &mut impl DeviceSliceMut<f64>,
        phi_oo: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let [.., vv, oo] = self.update_specs();
        contract(
            gpu,
            1.0,
            vv.0,
            (u, &vv.1),
            (g, &vv.2),
            0.0,
            (phi_vv, &vv.3),
            scratch,
        )?;
        contract(
            gpu,
            1.0,
            oo.0,
            (u, &oo.1),
            (g, &oo.2),
            0.0,
            (phi_oo, &oo.3),
            scratch,
        )
    }

    /// `E_corr = Σ_ijab (2 τ_ij^ab − τ_ij^ba) (ia|jb)`, `τ = t2 + t1 t1`,
    /// into `energy[0]` on `gpu`'s stream, over `g` as
    /// [`start`](ResidualPhase::start) left it: τ formed in the scratch,
    /// then two dot products, `2 τ·(ia|jb)` and `−τ·(ib|ja)`. At the
    /// start's amplitudes it is the DF-MP2 correlation energy.
    /// Enqueue-only.
    ///
    /// # Errors
    /// A contraction's or a permute's failure.
    #[debug_requires(
        eq!(g.len(), self.amplitudes())
            && eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(t2.len(), self.amplitudes())
            && lt!(0, energy.len())
            && le!(self.device_len(), scratch.len()),
        "(ia|jb) and the amplitudes whole, a double for the energy, the scratch the phase's"
    )]
    pub fn energy(
        &self,
        gpu: &GpuResources,
        g: &impl DeviceSlice<f64>,
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        energy: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let [_, tau, e1, e2, ..] = self.update_specs();
        let (mut tau_d, mut cs) = split_at_mut(scratch, self.amplitudes());
        permute(gpu, 1.0, (t2, &tau.3), 0.0, (&mut tau_d, &tau.3))?;
        contract(
            gpu,
            1.0,
            tau.0,
            (t1, &tau.1),
            (t1, &tau.2),
            1.0,
            (&mut tau_d, &tau.3),
            &mut cs,
        )?;
        let mut e = part_mut(energy, 0, 1);
        contract(
            gpu,
            2.0,
            e1.0,
            (&tau_d, &e1.1),
            (g, &e1.2),
            0.0,
            (&mut e, &e1.3),
            &mut cs,
        )?;
        contract(
            gpu,
            -1.0,
            e2.0,
            (&tau_d, &e2.1),
            (g, &e2.2),
            1.0,
            (&mut e, &e2.3),
            &mut cs,
        )
    }
}

/// [`most_bytes`] over the contractions, in doubles: `usize::MAX` for
/// one it refuses, so no grant holds it.
pub(crate) fn scratch(specs: &[Spec]) -> usize {
    most_bytes(specs.iter().map(|(spec, a, b, out)| (*spec, a, b, out)))
        .map_or(usize::MAX, |n| n / size_of::<f64>())
}
