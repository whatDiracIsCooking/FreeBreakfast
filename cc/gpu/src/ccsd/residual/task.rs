//! Runs one GPU's share of the residual phase's tasks
//! ([`ResidualPhase::run_share`]): the singles' and the doubles' rows of a
//! block of active occupied orbitals, with `B̃_vv` read in place or staged up.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Ring, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::ResidualPhase;
use crate::ccsd::Vv;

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
}
