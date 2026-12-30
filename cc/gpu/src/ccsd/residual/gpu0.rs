//! Holds gpu0's calls beside the residual phase's tasks: the start, the
//! Jacobi update, `u`, Φ and the energy, each over the phase's own scratch.

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part_mut, split_at_mut};
use fb_recipes::einsum::{Block, contract, permute};
use fb_recipes::{divide_t1, divide_t2};

use super::ResidualPhase;
use crate::ccsd::Vector;

/// The active orbitals' energies on the device.
pub struct Energies<'a, O, V> {
    /// The active occupied orbitals', `n_act`.
    pub occ: &'a O,
    /// The virtuals', `n_vir`.
    pub vir: &'a V,
}

impl ResidualPhase {
    /// The start on `gpu`'s stream: the undressed `(ia|jb)` from `b_ov`
    /// (`B_Q,ia` at `Q + n_aux (a + v i)`) into `g`, `o × o × v × v`, the
    /// layout [`run_share`](ResidualPhase::run_share) reads; `t`'s singles
    /// zero; and its doubles the MP2 amplitudes `t2 = (ia|jb) / D_ij^ab`
    /// over the active orbitals' energies `eps`. Their energy is
    /// [`energy`](ResidualPhase::energy)'s.
    /// Enqueue-only.
    ///
    /// # Errors
    /// A contraction's, a permute's, a zero's or a division's failure.
    #[debug_requires(
        eq!(b_ov.len(), self.n_aux * self.n_act * self.n_vir)
            && eq!(eps.occ.len(), self.n_act)
            && eq!(eps.vir.len(), self.n_vir),
        "B_ov is n_aux × n_act × n_vir, and an energy an active orbital"
    )]
    #[debug_requires(
        eq!(g.len(), self.amplitudes())
            && eq!(t.singles.len(), self.n_act * self.n_vir)
            && eq!(t.doubles.len(), self.amplitudes())
            && le!(self.device_len(), scratch.len()),
        "the amplitudes and (ia|jb) are whole, the scratch the phase's"
    )]
    pub fn start(
        &self,
        gpu: &GpuResources,
        b_ov: &impl DeviceSlice<f64>,
        eps: Energies<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        g: &mut impl DeviceSliceMut<f64>,
        t: Vector<&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (eps_occ, eps_vir) = (eps.occ, eps.vir);
        let (t1, t2) = (t.singles, t.doubles);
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
