//! Runs one GPU's share of the residual phase's tasks
//! ([`ResidualPhase::run_share`]): the singles' and the doubles' rows of a
//! block of active occupied orbitals, with `B̃_vv` read in place or staged up.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Part, PartMut, Ring, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::{Orbitals, ResidualPhase, Spec};
use crate::ccsd::Vv;

/// The operands a task reads, each the caller's on this GPU, whole.
struct Operands<'a> {
    /// `t2`.
    t2: Part<'a, f64>,
    /// `u = 2 t2 − t2ᵀ`.
    u: Part<'a, f64>,
    /// The undressed `(ia|jb)`.
    g: Part<'a, f64>,
    /// `B̃_oo`.
    oo: Part<'a, f64>,
    /// `B_ov`.
    ov: Part<'a, f64>,
    /// `B̃_vo`.
    vo: Part<'a, f64>,
    /// `F̃_ov`.
    f_ov: Part<'a, f64>,
    /// `F̃_vo`.
    f_vo: Part<'a, f64>,
    /// `F′_oo`.
    fp_oo: Part<'a, f64>,
    /// `F′_vv`.
    fp_vv: Part<'a, f64>,
}

/// What a task writes: its intermediates' slots of the scratch, the
/// contractions' own scratch and the result's two parts.
struct Slots<'a> {
    /// `Z_Q,id`.
    z: PartMut<'a, f64>,
    /// `(ki|lc)~`.
    tk: PartMut<'a, f64>,
    /// `W_klij`.
    wk: PartMut<'a, f64>,
    /// `X_kiac`, `(ki|ac)~` before it.
    x: PartMut<'a, f64>,
    /// `Y_aikc`.
    y: PartMut<'a, f64>,
    /// The contractions' scratch.
    cs: PartMut<'a, f64>,
    /// Ŝ.
    s: PartMut<'a, f64>,
    /// `Ω_i^a`.
    r1: PartMut<'a, f64>,
}

impl ResidualPhase {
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
        let (v, run) = (self.n_vir, self.n_vir * self.n_aux);
        let (k, n_gpus) = share;
        let at = Operands {
            t2: part(amplitudes.0, 0, amplitudes.0.len()),
            u: part(amplitudes.1, 0, amplitudes.1.len()),
            g: part(integrals.0, 0, integrals.0.len()),
            oo: part(integrals.1, 0, integrals.1.len()),
            ov: part(integrals.2, 0, integrals.2.len()),
            vo: part(integrals.3, 0, integrals.3.len()),
            f_ov: part(fock.0, 0, fock.0.len()),
            f_vo: part(fock.1, 0, fock.1.len()),
            fp_oo: part(fock.2, 0, fock.2.len()),
            fp_vv: part(fock.3, 0, fock.3.len()),
        };
        let [lz, lt, lw, lx, ly, lvv, _] = self.parts();
        let (z, mut rest) = split_at_mut(scratch, lz);
        let (tk, mut rest) = split_at_mut(&mut rest, lt);
        let (wk, mut rest) = split_at_mut(&mut rest, lw);
        let (x, mut rest) = split_at_mut(&mut rest, lx);
        let (y, mut rest) = split_at_mut(&mut rest, ly);
        let (mut vv_d, cs) = split_at_mut(&mut rest, lvv);
        let (s, r1) = split_at_mut(out, self.amplitudes());
        let mut slots = Slots {
            z,
            tk,
            wk,
            x,
            y,
            cs,
            s,
            r1,
        };
        let (host, nv) = match vv {
            Vv::Host(host) => (host, self.vir_width),
            Vv::Device(_) => (&[][..], v),
        };
        let mut staging = Ring::Home(staging);
        let mut first = true;
        for (_, block) in self.tasks().filter(|&(p, _)| p % n_gpus == k) {
            if self.vir_width == v && first {
                let dst = &mut part_mut(&mut vv_d, 0, run * v);
                staging = Ring::upload(gpu.stream(), ring, staging.fill(host)?, dst, true)?;
            }
            first = false;
            let all = Orbitals {
                first: 0,
                count: nv,
            };
            let specs = self.task_specs(block, all);
            self.singles(gpu, block, &specs, &at, &mut slots)?;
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
                let virtuals = Orbitals {
                    first: a0,
                    count: na,
                };
                let specs = self.task_specs(block, virtuals);
                self.virtual_block(gpu, &rows, &specs, &at, &mut slots)?;
            }
            self.x_and_y(gpu, block.count, &specs, &at, &mut slots)?;
            self.doubles(gpu, &specs, &at, &mut slots)?;
        }
        staging.home()
    }

    /// The singles' rows of block I before `B̃_vv`'s terms: D1, C1, `(ki|lc)~`
    /// and B1 into `Ω_i^a`, and Z.
    fn singles(
        &self,
        gpu: &GpuResources,
        block: Orbitals,
        specs: &[Spec; 19],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals {
            first: i0,
            count: ni,
        } = block;
        let [c1, tki, b1, zi, ..] = specs;
        // The singles: D1, C1, B1, then A1 beside (ki|ac)~ by virtual
        // block.
        let d1 = Block::of(&[v, o], &[0, i0], &[v, ni]).permuted(&[1, 0]);
        permute(gpu, 1.0, (&at.f_vo, &d1), 0.0, (&mut m.r1, &c1.3))?;
        contract(
            gpu,
            1.0,
            c1.0,
            (&at.u, &c1.1),
            (&at.f_ov, &c1.2),
            1.0,
            (&mut m.r1, &c1.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            tki.0,
            (&at.ov, &tki.1),
            (&at.oo, &tki.2),
            0.0,
            (&mut m.tk, &tki.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            -1.0,
            b1.0,
            (&m.tk, &b1.1),
            (&at.u, &b1.2),
            1.0,
            (&mut m.r1, &b1.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            zi.0,
            (&at.u, &zi.1),
            (&at.ov, &zi.2),
            0.0,
            (&mut m.z, &zi.3),
            &mut m.cs,
        )?;
        Ok(())
    }

    /// A1 into `Ω_i^a` and `(ki|ac)~` into X over one virtual block of
    /// `B̃_vv`, `rows`, at the block's two contractions of `specs`.
    fn virtual_block(
        &self,
        gpu: &GpuResources,
        rows: &Part<'_, f64>,
        specs: &[Spec; 19],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let [a1, kiac] = [&specs[4], &specs[5]];
        contract(
            gpu,
            1.0,
            a1.0,
            (rows, &a1.1),
            (&m.z, &a1.2),
            1.0,
            (&mut m.r1, &a1.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            kiac.0,
            (rows, &kiac.1),
            (&at.oo, &kiac.2),
            0.0,
            (&mut m.x, &kiac.3),
            &mut m.cs,
        )?;
        Ok(())
    }

    /// X and Y of a block of `ni` occupied orbitals, from `(ki|ac)~` in X's
    /// slot.
    fn x_and_y(
        &self,
        gpu: &GpuResources,
        ni: usize,
        specs: &[Spec; 19],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let [_, _, _, _, _, _, xi, yai, y1, y2, ..] = specs;
        // Y = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc, and
        // X = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc), for i in I.
        let whole_xy = Block::whole(&[ni, o, v, v]);
        permute(gpu, -1.0, (&m.x, &whole_xy), 0.0, (&mut m.y, &whole_xy))?;
        contract(
            gpu,
            -0.5,
            xi.0,
            (&at.t2, &xi.1),
            (&at.g, &xi.2),
            1.0,
            (&mut m.x, &xi.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            2.0,
            yai.0,
            (&at.vo, &yai.1),
            (&at.ov, &yai.2),
            1.0,
            (&mut m.y, &yai.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            y1.0,
            (&at.u, &y1.1),
            (&at.g, &y1.2),
            1.0,
            (&mut m.y, &y1.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            -0.5,
            y2.0,
            (&at.u, &y2.1),
            (&at.g, &y2.2),
            1.0,
            (&mut m.y, &y2.3),
            &mut m.cs,
        )?;
        Ok(())
    }

    /// Ŝ's rows of block I from the intermediates: `½ (ai|bj)~`, W and
    /// `½ B2`, C2, D2 and E2.
    fn doubles(
        &self,
        gpu: &GpuResources,
        specs: &[Spec; 19],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let [.., sai, w1, w2, b2, c2a, c2b, d2, e2a, e2b] = specs;
        // Ŝ rows I: ½ (ai|bj)~, ½ B2, C2, D2, E2.
        contract(
            gpu,
            0.5,
            sai.0,
            (&at.vo, &sai.1),
            (&at.vo, &sai.2),
            0.0,
            (&mut m.s, &sai.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            w1.0,
            (&at.oo, &w1.1),
            (&at.oo, &w1.2),
            0.0,
            (&mut m.wk, &w1.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            w2.0,
            (&at.g, &w2.1),
            (&at.t2, &w2.2),
            1.0,
            (&mut m.wk, &w2.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            0.5,
            b2.0,
            (&m.wk, &b2.1),
            (&at.t2, &b2.2),
            1.0,
            (&mut m.s, &b2.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            -0.5,
            c2a.0,
            (&m.x, &c2a.1),
            (&at.t2, &c2a.2),
            1.0,
            (&mut m.s, &c2a.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            -1.0,
            c2b.0,
            (&m.x, &c2b.1),
            (&at.t2, &c2b.2),
            1.0,
            (&mut m.s, &c2b.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            0.5,
            d2.0,
            (&m.y, &d2.1),
            (&at.u, &d2.2),
            1.0,
            (&mut m.s, &d2.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            1.0,
            e2a.0,
            (&at.t2, &e2a.1),
            (&at.fp_vv, &e2a.2),
            1.0,
            (&mut m.s, &e2a.3),
            &mut m.cs,
        )?;
        contract(
            gpu,
            -1.0,
            e2b.0,
            (&at.t2, &e2b.1),
            (&at.fp_oo, &e2b.2),
            1.0,
            (&mut m.s, &e2b.3),
            &mut m.cs,
        )?;
        Ok(())
    }
}
