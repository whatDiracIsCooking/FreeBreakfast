//! Walks one class's batch axis backwards, from its slabs and tables
//! through the finish to each term's adjoint onto the bars and Λ.
//!
//! # The walk backwards
//!
//! A class builds its intermediates as the forward does, then walks its
//! batch axis: each step builds its slabs and its tables, reads them back,
//! and runs **the finish backwards** on the host, PySCF's
//! `_norm_to_energy` and its derivatives (Park Eqs. 36–38): with `T = −1 /
//! (Δ + H/N)`, `∂E/∂N = 2T + ΔT²`, `∂E/∂H = T²` and `∂E/∂Δ = N T²`,
//! spread onto the table entries a perturber packs (its pair's two, each
//! at its scale) as the multipliers `p` and `q`, and `∂E/∂Δ` onto the
//! orbital energies Δ reads, `+` a virtual's and `−` a core's. A
//! perturber the guard drops takes none. The multipliers go up, every
//! norm term's adjoint is taken against `p` and every H term's against
//! `q`, onto the slab bars, `h1e_v`'s, the RDMs' bars and the
//! intermediates' bars, and each slab bar onto Λ. **`h1e_v`'s bar** is
//! the batch's rows of `h1e_v_sr`'s or `h1e_v_sir`'s, or Si's columns of
//! `h1e_v_si`'s, whose bar is taken on the dense copy the forward reads
//! and permuted back into the strided block. Srsi, whose finish pairs rows
//! of different slabs, walks twice: its whole tables first, its finish
//! once, then the slabs again against the multipliers' rows.
//!
//! **A one-function class** (Srs at two active electrons, Sij at two
//! active holes; [`super::sc`], "The walk") has `c_k = −1 / (Δ_k + η)`:
//! `∂E/∂N_k = c_k`, nothing on H, and `N_k c_k²` on Δ_k and summed into
//! η̄, which goes onto η = ⟨X, Y⟩ / ⟨Y, Y⟩'s blocks after the walk, `X̄ =
//! η̄ Y / S` and `Ȳ = η̄ (X − 2η Y) / S`, S = ⟨Y, Y⟩, Srs's Y read back
//! through its permute.
//!
//! **Sijrs** (`sijrs_adjoint_kernel`'s): `E = Σ g θ / D` is quadratic in
//! `g` with a symmetric kernel, so `ḡ = 2 θ / D`, permuted back to the
//! slab's layout; and `∂E/∂D = −g θ / D²` summed onto the four orbital
//! energies of D = ε_i + ε_j − ε_a − ε_b by gemms against ones, the
//! product `g ⊙ θ / D²` by `divide_t1` a second time and a strided-batched
//! gemm of `1 × 1` products.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::bars::EnergyBars;
#[cfg(doc)]
use super::classes::sijrs_along;
use super::einsum_bars::term_adjoint;
use super::finish::{Finish, Seed, onto_energies, takes_one_function};
use super::helpers::{dispatch, earlier, missing, offsets, whole_mut};
use super::sc::{
    ClassEnergy, EnergyInputs, NUMERICAL_ZERO, Src, Term, builds, extent, h_terms, h1e_v_dims,
    norm_builds, norm_terms, one_function, reads_state, slab_dims, slabs, table_count, whole_count,
    without_overlap,
};
use super::sweep::builds_adjoint;
use crate::class::Class;
use crate::integrals::{BlockSource, Counts, ExtBlock, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{Intermediate, make, quadratic};

/// What every step of a reverse walk reads.
pub(super) struct Back<'w, 'a, B, H> {
    pub(super) gpu: &'w GpuResources,
    pub(super) counts: &'w Counts,
    pub(super) blocks: &'w B,
    pub(super) inputs: &'w EnergyInputs<'a>,
    pub(super) host: &'w mut Option<H>,
}

/// The Sijrs walk's tenants of its scratch, in the carve's order.
struct SijrsRoom<'s> {
    /// A slab as built, then θ and θ / D.
    slab_buf: PartMut<'s, f64>,
    /// The slab laid `[j][i][a][b]`.
    gp: PartMut<'s, f64>,
    /// A slab's bar, and its products.
    prod: PartMut<'s, f64>,
    /// ε_a + ε_b − ε_i.
    w: PartMut<'s, f64>,
    /// The core's orbital energies.
    eps: PartMut<'s, f64>,
    /// The norm and the energy.
    acc: PartMut<'s, f64>,
    ones: PartMut<'s, f64>,
    sum_b: PartMut<'s, f64>,
    sum_ab: PartMut<'s, f64>,
    /// The orbital energies' bars, core then virtual.
    e_bar: PartMut<'s, f64>,
    /// ε̇_a + ε̇_b − ε̇_i, empty without a direction.
    w_dot: PartMut<'s, f64>,
    /// ε̇_j.
    e_dot: PartMut<'s, f64>,
}

/// One slab of the Sijrs walk: its core batch `b0..b1`, its length and
/// that length as BLAS takes it.
#[derive(Clone, Copy)]
struct SijrsSlab {
    b0: usize,
    b1: usize,
    len: usize,
    k: i32,
}

impl<B: BlockSource, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Back<'_, '_, B, H> {
    /// `src` read back through the host end.
    #[track_caller]
    fn read(&mut self, src: &impl DeviceSlice<f64>) -> Result<Vec<f64>> {
        let end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = end[..src.len()].to_vec();
        *self.host = Some(end);
        Ok(out)
    }

    /// The tables `src` read back into the host end, behind the
    /// `src.len()` doubles [`Back::multipliers`] writes in its head.
    #[track_caller]
    fn tables(&mut self, src: &impl DeviceSlice<f64>) -> Status {
        let len = src.len();
        let end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        let mut end = turn_read!(self.gpu.stream().download(end, src)?)?;
        end.copy_within(..len, len);
        *self.host = Some(end);
        Ok(())
    }

    /// The multipliers `dst` from the tables [`Back::tables`] read, both
    /// `dst.len()` doubles: `walk` given the tables and the multipliers'
    /// two halves, zeroed, in the host end, then up into `dst`.
    #[track_caller]
    fn multipliers(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        walk: impl FnOnce(&[f64], (&mut [f64], &mut [f64])),
    ) -> Status {
        let len = dst.len();
        let mut end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        {
            let (mult, rest) = end.split_at_mut(len);
            mult.fill(0.0);
            walk(&rest[..len], mult.split_at_mut(len / 2));
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// Sijrs backwards (the module's "The walk backwards"), its energy's
    /// bars at `weight`: per slab the forward's θ / D, the slab's bar 2 θ /
    /// D onto Λ, then θ / D² and `g ⊙ θ / D²` summed onto the orbital
    /// energies. With `along`, the orbital energies' direction `(ε̇_core,
    /// ε̇_virt)`, those bars' tangent along it at fixed B instead
    /// ([`sijrs_along`]): `Ḋ θ / D` by a scale per j and one per (i, a,
    /// b), the bar `−2 Ḋ θ / D²` onto Λ, and `−2 g ⊙ Ḋ θ / D³` summed onto
    /// the orbital energies, the slab built a second time for g.
    ///
    /// Over several `weights`, one a seed of `bars` and `lambdas`: the
    /// slab once, each seed's bar onto its Λ but at a weight of zero, and
    /// the orbital energies' sums once at weight one, each seed's its
    /// weight's multiple on the host. `along` takes one.
    pub(super) fn sijrs<L: LambdaTarget>(
        &mut self,
        step: usize,
        weights: &[f64],
        along: Option<(&[f64], &[f64])>,
        bars: &mut [EnergyBars<'_>],
        lambdas: &mut [L],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        if along.is_some() && weights.len() != 1 {
            return Err(Error::config(format!(
                "nevpt2 Sijrs tangent along the orbital energies: one seed, not {}",
                weights.len()
            )));
        }
        // One seed's sums on the device at its weight, as ever; several
        // seeds' at weight one, scaled per seed on the host.
        let one = weights.len() == 1;
        let unit = if one { weights[0] } else { 1.0 };
        let silent = weights.iter().all(|&w| w == 0.0);
        let gpu = self.gpu;
        let (nc, nv) = (self.counts.core, self.counts.virt);
        let len = step * nv * nc * nv;
        let run = nc * step * nv;
        let (slab_buf, mut rest) = split_at_mut(scratch, len);
        let (gp, mut rest) = split_at_mut(&mut rest, len);
        let (prod, mut rest) = split_at_mut(&mut rest, len);
        let (w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
        let (eps, mut rest) = split_at_mut(&mut rest, nc);
        let (acc, mut rest) = split_at_mut(&mut rest, 2);
        let (ones, mut rest) = split_at_mut(&mut rest, run);
        let (sum_b, mut rest) = split_at_mut(&mut rest, run);
        let (sum_ab, mut rest) = split_at_mut(&mut rest, nc * step);
        let (e_bar, mut rest) = split_at_mut(&mut rest, nc + nv);
        let tail = if along.is_some() { nc * nv * nv } else { 0 };
        let (w_dot, e_dot) = split_at_mut(&mut rest, tail);
        let mut room = SijrsRoom {
            slab_buf,
            gp,
            prod,
            w,
            eps,
            acc,
            ones,
            sum_b,
            sum_ab,
            e_bar,
            w_dot,
            e_dot,
        };
        self.sijrs_values(along, &mut room)?;
        gpu.stream().zero(&mut room.acc)?;
        gpu.stream().zero(&mut room.e_bar)?;
        let mut b0 = 0;
        while b0 < nc {
            let b1 = (b0 + step).min(nc);
            let len = (b1 - b0) * nv * nc * nv;
            let k = dispatch("a slab", len)?;
            let at = SijrsSlab { b0, b1, len, k };
            self.sijrs_forward(&at, &mut room)?;
            // Every bar below is the weight's multiple, so at a weight of
            // zero (QD at a coupling's W^PQ, tr W^PQ = R_P · R_Q = 0) the
            // batch adds nothing past its norm and energy. Walked, its 1 × 1
            // batched products at α = 0 are a cuBLAS memset a batch, n_core²
            // n_virt² host launches: 24 s of decapentaene's 32 s walk.
            if silent {
                b0 = b1;
                continue;
            }
            if along.is_some() {
                self.sijrs_along_bar(&at, unit, &mut lambdas[0], &mut room)?;
                self.sijrs_along_energies(&at, unit, &mut room)?;
            } else {
                self.sijrs_bars(&at, weights, unit, lambdas, &mut room)?;
            }
            b0 = b1;
        }
        let sums = self.read(&part(&room.acc, 0, 2))?;
        let e = self.read(&part(&room.e_bar, 0, nc + nv))?;
        for (bars, &weight) in bars.iter_mut().zip(weights) {
            let scale = if one { 1.0 } else { weight };
            for (to, v) in bars.e_core.iter_mut().zip(&e[..nc]) {
                *to += scale * v;
            }
            for (to, v) in bars.e_virt.iter_mut().zip(&e[nc..]) {
                *to += scale * v;
            }
        }
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }

    /// The Sijrs walk's host values up into `room`: ε_a + ε_b − ε_i, the
    /// core's orbital energies and the ones, and with `along` the
    /// direction's ε̇_a + ε̇_b − ε̇_i and ε̇_j.
    #[track_caller]
    fn sijrs_values(
        &mut self,
        along: Option<(&[f64], &[f64])>,
        room: &mut SijrsRoom<'_>,
    ) -> Status {
        let nc = self.counts.core;
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        let values = e_core.iter().flat_map(|&ei| {
            e_virt
                .iter()
                .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
        });
        self.put(&mut room.w, values)?;
        self.put(&mut room.eps, e_core.iter().copied())?;
        self.put(&mut room.ones, std::iter::repeat(1.0))?;
        if let Some((core_dot, virt_dot)) = along {
            // ẇ = ε̇_a + ε̇_b − ε̇_i, laid as w, and ε̇_j: Ḋ = ε̇_j − ẇ.
            let values = core_dot.iter().flat_map(|&ei| {
                virt_dot
                    .iter()
                    .flat_map(move |&ea| virt_dot.iter().map(move |&eb| ea + eb - ei))
            });
            self.put(&mut room.w_dot, values)?;
            self.put(
                &mut part_mut(&mut room.e_dot, 0, nc),
                core_dot.iter().copied(),
            )?;
        }
        Ok(())
    }

    /// One slab's forward: g laid `[j][i][a][b]`, θ and θ / D, and its
    /// norm and energy summed onto `room.acc`.
    #[track_caller]
    fn sijrs_forward(&self, at: &SijrsSlab, room: &mut SijrsRoom<'_>) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (nc, nv) = (counts.core, counts.virt);
        let SijrsSlab { b0, b1, len, k } = *at;
        let nb = b1 - b0;
        let mut g = part_mut(&mut room.slab_buf, 0, len);
        slab(
            gpu,
            counts,
            self.blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut room.gp, 0, 0),
        )?;
        // The forward's θ and θ / D, sc.rs's Sijrs.
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        let mut gpl = part_mut(&mut room.gp, 0, len);
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
        let gpr = part(&gpl, 0, len);
        permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
        let swapped = laid.permuted(&[0, 1, 3, 2]);
        permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
        let mut norm = part_mut(&mut room.acc, 0, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
        let eps_vir = part(&room.w, b0 * nv * nv, nb * nv * nv);
        let eps_occ = part(&room.eps, 0, nc);
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        let mut energy = part_mut(&mut room.acc, 1, 1);
        gpu.gemm(
            OP_N,
            OP_N,
            1,
            1,
            k,
            1.0,
            &gpr,
            1,
            &g,
            k,
            1.0,
            &mut energy,
            1,
        )?;
        Ok(())
    }

    /// One slab's bars: ḡ = 2 θ / D onto each seed's Λ at its weight, a
    /// weight of zero's none, then `g ⊙ θ / D²` at `unit` summed onto the
    /// orbital energies.
    #[track_caller]
    fn sijrs_bars<L: LambdaTarget>(
        &self,
        at: &SijrsSlab,
        weights: &[f64],
        unit: f64,
        lambdas: &mut [L],
        room: &mut SijrsRoom<'_>,
    ) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (nc, nv) = (counts.core, counts.virt);
        let SijrsSlab { b0, b1, len, k } = *at;
        let nb = b1 - b0;
        let run = room.ones.len();
        let mut g = part_mut(&mut room.slab_buf, 0, len);
        let gpr = part(&room.gp, 0, len);
        let eps_vir = part(&room.w, b0 * nv * nv, nb * nv * nv);
        let eps_occ = part(&room.eps, 0, nc);
        let mut bar = part_mut(&mut room.prod, 0, len);
        let back = Block::whole(&[nc, nb, nv, nv]).permuted(&[1, 2, 0, 3]);
        let raw = Block::whole(&[nb, nv, nc, nv]);
        // ḡ[i, a, j, b] = 2 τ[j, i, a, b], onto each seed's Λ.
        for (&weight, lambda) in weights.iter().zip(lambdas.iter_mut()) {
            if weight == 0.0 {
                continue;
            }
            permute(gpu, 2.0 * weight, (&g, &back), 0.0, (&mut bar, &raw))?;
            slab_adjoint(
                gpu,
                counts,
                self.blocks,
                ExtBlock::Sijrs,
                b0..b1,
                &bar,
                lambda,
                &mut part_mut(&mut room.sum_ab, 0, 0),
            )?;
        }
        // P = g ⊙ θ / D², laid [j][i][a][b].
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, unit, &gpr, 1, 1, &g, 1, 1, 0.0, &mut bar, 1, 1, k,
        )?;
        onto_energies(
            gpu,
            (nc, nv),
            (b0, nb),
            &part(&bar, 0, len),
            &part(&room.ones, 0, run),
            (&mut room.sum_b, &mut room.sum_ab),
            &mut room.e_bar,
        )?;
        Ok(())
    }

    /// One slab's bar's tangent along the orbital energies: Ḋ θ / D from
    /// the forward's θ / D, then `−2 Ḋ θ / D²` at `unit` onto `lambda`.
    #[track_caller]
    fn sijrs_along_bar<L: LambdaTarget>(
        &self,
        at: &SijrsSlab,
        unit: f64,
        lambda: &mut L,
        room: &mut SijrsRoom<'_>,
    ) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (nc, nv) = (counts.core, counts.virt);
        let SijrsSlab { b0, b1, len, k } = *at;
        let nb = b1 - b0;
        let g = part(&room.slab_buf, 0, len);
        let mut gpl = part_mut(&mut room.gp, 0, len);
        let eps_vir = part(&room.w, b0 * nv * nv, nb * nv * nv);
        let eps_occ = part(&room.eps, 0, nc);
        let mut bar = part_mut(&mut room.prod, 0, len);
        let back = Block::whole(&[nc, nb, nv, nv]).permuted(&[1, 2, 0, 3]);
        let raw = Block::whole(&[nb, nv, nc, nv]);
        // Ḋ θ / D = ε̇_j θ / D − ẇ[i, a, b] θ / D, laid [j][i][a][b]:
        // ẇ's slab over every j, then the two scales.
        let r = nb * nv * nv;
        let (nc32, r32) = (dispatch("n_core", nc)?, dispatch("a slab's row", r)?);
        let row = part(&room.w_dot, b0 * nv * nv, r);
        gpu.gemm(
            OP_N,
            OP_N,
            r32,
            nc32,
            1,
            1.0,
            &row,
            r32,
            &part(&room.ones, 0, nc),
            1,
            0.0,
            &mut bar,
            r32,
        )?;
        let (td, gd) = (part(&bar, 0, len), part(&g, 0, len));
        gpu.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, -1.0, &gd, 1, 1, &td, 1, 1, 0.0, &mut gpl, 1, 1, k,
        )?;
        let stride = i64::from(r32);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            r32,
            1,
            1,
            1.0,
            &gd,
            r32,
            stride,
            &part(&room.e_dot, 0, nc),
            1,
            1,
            1.0,
            &mut gpl,
            r32,
            stride,
            nc32,
        )?;
        // The bar's tangent −2 Ḋ θ / D², onto Λ.
        divide_t1(gpu, &eps_occ, &eps_vir, &mut gpl)?;
        permute(
            gpu,
            -2.0 * unit,
            (&part(&gpl, 0, len), &back),
            0.0,
            (&mut bar, &raw),
        )?;
        slab_adjoint(
            gpu,
            counts,
            self.blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &bar,
            lambda,
            &mut part_mut(&mut room.sum_ab, 0, 0),
        )?;
        Ok(())
    }

    /// One slab's orbital-energy sums' tangent: `−2 g ⊙ Ḋ θ / D³` at
    /// `unit`, g built again and laid, summed onto the orbital energies.
    #[track_caller]
    fn sijrs_along_energies(&self, at: &SijrsSlab, unit: f64, room: &mut SijrsRoom<'_>) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (nc, nv) = (counts.core, counts.virt);
        let SijrsSlab { b0, b1, len, k } = *at;
        let nb = b1 - b0;
        let run = room.ones.len();
        let mut g = part_mut(&mut room.slab_buf, 0, len);
        let mut gpl = part_mut(&mut room.gp, 0, len);
        let eps_vir = part(&room.w, b0 * nv * nv, nb * nv * nv);
        let eps_occ = part(&room.eps, 0, nc);
        let mut bar = part_mut(&mut room.prod, 0, len);
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        // P's tangent −2 g ⊙ Ḋ θ / D³, g built again and laid.
        divide_t1(gpu, &eps_occ, &eps_vir, &mut gpl)?;
        slab(
            gpu,
            counts,
            self.blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut bar, 0, 0),
        )?;
        permute(gpu, 1.0, (&part(&g, 0, len), &from), 0.0, (&mut bar, &laid))?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            1,
            1,
            1,
            -2.0 * unit,
            &part(&bar, 0, len),
            1,
            1,
            &part(&gpl, 0, len),
            1,
            1,
            0.0,
            &mut g,
            1,
            1,
            k,
        )?;
        onto_energies(
            gpu,
            (nc, nv),
            (b0, nb),
            &part(&g, 0, len),
            &part(&room.ones, 0, run),
            (&mut room.sum_b, &mut room.sum_ab),
            &mut room.e_bar,
        )?;
        Ok(())
    }

    /// Any class but Sijrs backwards from `seeds`, all of one kind: its
    /// intermediates, the walk and each seed's finish backwards, then each
    /// seed's intermediates backwards. A transition entry's builds its norm
    /// intermediates alone, less their rows that read δ alone, and walks
    /// its norm terms that read the state (`super::sc`'s "A transition
    /// entry"). The intermediates, the slabs and the tables are formed
    /// once; each seed's multipliers, terms backwards and slab bars onto
    /// its Λ are taken in turn over the one walk's room, its intermediates'
    /// bars and Srsi's whole multipliers its own.
    #[expect(
        clippy::too_many_lines,
        reason = "the class's intermediates, its walk or two and the sweep, in order"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "each seed's energy beside its one-function reads"
    )]
    #[track_caller]
    pub(super) fn class<L: LambdaTarget>(
        &mut self,
        class: Class,
        step: usize,
        (seeds, amplitudes, read): (&[Seed<'_>], &mut [f64], [&mut [f64]; 3]),
        bars: &mut [EnergyBars<'_>],
        lambdas: &mut [L],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<(ClassEnergy, Option<(f64, f64)>)>> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc, nv) = (counts.act, counts.core, counts.virt);
        let inputs = *self.inputs;
        // The state's own entry, at its own multipliers or fixed ones;
        // every seed is of the first's kind (`run`'s check).
        let own = !matches!(seeds.first(), Some(Seed::Transition(_)));
        let built = if own {
            builds(class)
        } else {
            norm_builds(class)
        };
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let whole = whole_count(class, counts);
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut made_bars, mut rest) = split_at_mut(&mut rest, seeds.len() * made_len);
        let (mut tables_whole, mut rest) = split_at_mut(&mut rest, 2 * whole);
        let (mut mult_whole, mut region) = split_at_mut(&mut rest, 2 * seeds.len() * whole);

        // The intermediates, as the forward builds them.
        let intermediates = scope!(trace, "intermediates");
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(&mut made, at);
            let earlier = earlier(&built[..k], &lens, &done);
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut region)?;
            if !own {
                without_overlap(gpu, which, n, inputs.delta, &mut out, &mut region)?;
            }
            at += lens[k];
        }
        drop(intermediates);
        let made = part(&made, 0, made_len);
        gpu.stream().zero(&mut made_bars)?;
        let offsets = offsets(&lens);
        let get = |which: Intermediate| -> Part<'_, f64> {
            let at: usize = built
                .iter()
                .zip(&lens)
                .take_while(|(b, _)| **b != which)
                .map(|(_, len)| len)
                .sum();
            part(&made, at, which.len(n))
        };
        let index = |which: Intermediate| built.iter().position(|&b| b == which);
        let eta = match one_function(class) {
            Some((metric, dyall)) if own => {
                let one = match seeds.first() {
                    Some(&Seed::Fixed { one, .. }) => one,
                    _ => None,
                };
                self.eta((class, one), get(metric), get(dyall), &mut region)?
            }
            _ => None,
        };
        // A transition entry's terms: the norm's that read the state.
        let norm_terms: Vec<Term> = norm_terms(class)
            .iter()
            .filter(|t| own || reads_state(t.2))
            .copied()
            .collect();
        let h_terms = if own { h_terms(class) } else { &[] };
        if whole > 0 {
            gpu.stream().zero(&mut tables_whole)?;
        }

        // The first seed's finish writes the walk's amplitudes, every
        // seed's the same, and what a fixed seed read (`fixed`'s one).
        let mut first_rows = Some((amplitudes, read));
        let mut outs: Vec<Finish<'_, '_>> = seeds
            .iter()
            .map(|&seed| {
                let mut out = Finish::new(counts, seed, first_rows.take().unwrap_or_default());
                out.eta = eta.map(|(e, _)| e);
                out.read_eta = eta.map(|(e, s)| (e * s, s));
                out
            })
            .collect();
        let first = slabs(class)[0];
        let extent = extent(class, counts);
        let all = [n; 6];
        // Srsi walks twice: its tables first, then the reverse.
        let passes: &[bool] = if whole > 0 { &[false, true] } else { &[true] };
        for &reverse in passes {
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + step).min(extent);
                let nb = b1 - b0;
                let dims: Vec<[usize; 4]> = slabs(class)
                    .iter()
                    .map(|&b| slab_dims(b, counts, nb))
                    .collect();
                let slens: Vec<usize> = dims.iter().map(|d| d.iter().product()).collect();
                let second = slens.get(1).copied().unwrap_or(0);
                let (mut x, mut rest) = split_at_mut(&mut region, slens[0]);
                let (mut y, mut rest) = split_at_mut(&mut rest, second);
                let (mut xb, mut rest) = split_at_mut(&mut rest, slens[0]);
                let (mut yb, mut rest) = split_at_mut(&mut rest, second);
                let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
                let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
                let (mut h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
                let count = table_count(class, counts, nb);
                let (mut tables_step, mut rest) = split_at_mut(&mut rest, 2 * count);
                let (mut mult_step, mut work) = split_at_mut(&mut rest, 2 * count);
                slab(gpu, counts, self.blocks, first, b0..b1, &mut x, &mut work)?;
                if let Some(&s) = slabs(class).get(1) {
                    slab(gpu, counts, self.blocks, s, b0..b1, &mut y, &mut work)?;
                }
                // The batch's h1e_v, as the forward reads it: Si's columns
                // laid dense, the others' rows.
                // Si's batch of columns, over the core.
                let si_block =
                    (class == Class::Si).then(|| Block::of(&[n, nc], &[0, b0], &[n, nb]));
                let laid = Block::whole(&[n, nb]);
                let h1e_v = match &si_block {
                    Some(block) => {
                        let from = (&inputs.h1e_v_si, block);
                        permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &laid))?;
                        part(&h1e_copy, 0, copy)
                    }
                    None if class == Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                    None if class == Class::Sir => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
                    None => part(&h1e_copy, 0, 0),
                };
                let slab_parts = [part(&x, 0, slens[0]), part(&y, 0, second)];
                let resolve = |src: Src| -> (Part<'_, f64>, &[usize]) {
                    match src {
                        Src::Slab(k) => (slab_parts[k], &dims[k][..]),
                        Src::Made(i) => (get(i), &all[..i.rank()]),
                        Src::Dm1 => (inputs.dm1, &all[..2]),
                        Src::Dm2 => (inputs.dm2, &all[..4]),
                        Src::Dm3 => (inputs.dm3, &all[..6]),
                        Src::H1eV => (h1e_v, &h1e_dims[..]),
                    }
                };
                let row = b0 * nv * nc;
                if !reverse || whole == 0 {
                    // The step's tables: Srsi's rows of its whole ones.
                    let (norm_at, h_at, mut tab) = if whole > 0 {
                        (row, whole + row, part_mut(&mut tables_whole, 0, 2 * whole))
                    } else {
                        gpu.stream().zero(&mut tables_step)?;
                        (0, count, part_mut(&mut tables_step, 0, 2 * count))
                    };
                    let _tables = scope!(trace, "tables");
                    let (_, mut from) = split_at_mut(&mut tab, norm_at);
                    let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
                    for (terms, table) in [(&norm_terms[..], &mut t_norm), (h_terms, &mut t_h)] {
                        for &(spec, alpha, srcs) in terms {
                            let operands: Vec<(Part<'_, f64>, &[usize])> =
                                srcs.iter().map(|&s| resolve(s)).collect();
                            quadratic(gpu, spec, &operands, inputs.delta, alpha, table, &mut work)?;
                        }
                    }
                }
                // The step's tables, behind the multipliers in the host end.
                if whole == 0 {
                    self.tables(&part(&tables_step, 0, 2 * count))?;
                }
                if !reverse {
                    b0 = b1;
                    continue;
                }
                for (s, (out, (bars, lambda))) in outs
                    .iter_mut()
                    .zip(bars.iter_mut().zip(lambdas.iter_mut()))
                    .enumerate()
                {
                    // The multipliers: the step's, or Srsi's rows of the
                    // seed's whole.
                    if whole == 0 {
                        let mut to = part_mut(&mut mult_step, 0, 2 * count);
                        self.multipliers(&mut to, |tables, (p, q)| {
                            let (norm, h) = tables.split_at(count);
                            out.walk(class, &inputs, (b0, b1), (norm, h), (p, q));
                        })?;
                    }
                    let (p, q) = if whole > 0 {
                        let (rows, base) = (nb * nv * nc, 2 * s * whole);
                        (
                            part(&mult_whole, base + row, rows),
                            part(&mult_whole, base + whole + row, rows),
                        )
                    } else {
                        (part(&mult_step, 0, count), part(&mult_step, count, count))
                    };
                    let _terms = scope!(trace, "terms backwards");
                    gpu.stream().zero(&mut xb)?;
                    gpu.stream().zero(&mut yb)?;
                    gpu.stream().zero(&mut h1e_bar)?;
                    for (terms, bar) in [(&norm_terms[..], p), (h_terms, q)] {
                        for &(spec, alpha, srcs) in terms {
                            let operands: Vec<(Part<'_, f64>, &[usize])> =
                                srcs.iter().map(|&s| resolve(s)).collect();
                            for (k, &src) in srcs.iter().enumerate() {
                                let mut to = match src {
                                    Src::Slab(0) => whole_mut(&mut xb),
                                    Src::Slab(_) => whole_mut(&mut yb),
                                    Src::Made(i) => {
                                        let j = index(i).ok_or_else(|| missing(class, i))?;
                                        let at = s * made_len + offsets[j];
                                        part_mut(&mut made_bars, at, lens[j])
                                    }
                                    Src::Dm1 => whole_mut(&mut bars.dm1),
                                    Src::Dm2 => whole_mut(&mut bars.dm2),
                                    Src::Dm3 => whole_mut(&mut bars.dm3),
                                    // Si's onto its dense copy's bar, laid
                                    // back after the step's terms.
                                    Src::H1eV => match class {
                                        Class::Sr => part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n),
                                        Class::Sir => {
                                            part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc)
                                        }
                                        _ => whole_mut(&mut h1e_bar),
                                    },
                                };
                                term_adjoint(
                                    gpu,
                                    spec,
                                    &operands,
                                    k,
                                    &mut to,
                                    (bar, inputs.delta),
                                    alpha,
                                    &mut work,
                                )?;
                            }
                        }
                    }
                    if let Some(block) = &si_block {
                        let from = (&part(&h1e_bar, 0, copy), &laid);
                        permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, block))?;
                    }
                    for (slab_at, &block) in slabs(class).iter().enumerate() {
                        let bar = if slab_at == 0 {
                            part(&xb, 0, slens[0])
                        } else {
                            part(&yb, 0, second)
                        };
                        slab_adjoint(
                            gpu,
                            counts,
                            self.blocks,
                            block,
                            b0..b1,
                            &bar,
                            &mut *lambda,
                            &mut work,
                        )?;
                    }
                }
                b0 = b1;
            }
            if whole > 0 && !reverse {
                self.tables(&part(&tables_whole, 0, 2 * whole))?;
                for (s, out) in outs.iter_mut().enumerate() {
                    let mut to = part_mut(&mut mult_whole, 2 * s * whole, 2 * whole);
                    self.multipliers(&mut to, |tables, (p, q)| {
                        let (norm, h) = tables.split_at(whole);
                        out.walk(class, &inputs, (0, nv), (norm, h), (p, q));
                    })?;
                }
            }
        }

        // Each seed's η bar onto its blocks, then its intermediates
        // backwards.
        let _backwards = scope!(trace, "intermediates backwards");
        let mut done = Vec::new();
        for (s, (out, bars)) in outs.into_iter().zip(bars.iter_mut()).enumerate() {
            let mut made_bar = part_mut(&mut made_bars, s * made_len, made_len);
            if let (Some((metric, dyall)), Some((eta, yy))) = (one_function(class), eta) {
                let (m, d) = (index(metric), index(dyall));
                let (Some(m), Some(d)) = (m, d) else {
                    return Err(missing(class, metric));
                };
                let (scale, b) = if let Seed::Fixed { eta: (a, b), .. } = out.seed {
                    (a, b)
                } else {
                    let scale = out.eta_bar / yy;
                    (scale, -2.0 * eta * scale)
                };
                let whole4 = Block::whole(&[n; 4]);
                // Srs's Y is rm2 read `pqba`.
                let y_view = if class == Class::Srs {
                    whole4.permuted(&[0, 1, 3, 2])
                } else {
                    whole4
                };
                permute(
                    gpu,
                    scale,
                    (&get(metric), &y_view),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[d], lens[d]), &whole4),
                )?;
                permute(
                    gpu,
                    scale,
                    (&get(dyall), &y_view),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
                )?;
                permute(
                    gpu,
                    b,
                    (&get(metric), &whole4),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
                )?;
            }
            builds_adjoint(
                gpu,
                n,
                &inputs,
                built,
                made,
                &lens,
                &mut made_bar,
                bars,
                &mut region,
            )?;
            for (to, v) in bars.e_core.iter_mut().zip(&out.core_bar) {
                *to += v;
            }
            for (to, v) in bars.e_virt.iter_mut().zip(&out.virt_bar) {
                *to += v;
            }
            done.push((
                ClassEnergy {
                    norm: out.sums.0,
                    energy: out.sums.1,
                    amplitudes: Vec::new(),
                },
                out.read_eta,
            ));
        }
        Ok(done)
    }

    /// A one-function class's η and ⟨Y, Y⟩, or none: the forward's test,
    /// or `one` where a seed holds the form, and its dots ([`super::sc`],
    /// "The walk").
    #[track_caller]
    fn eta(
        &mut self,
        (class, one): (Class, Option<bool>),
        metric: Part<'_, f64>,
        dyall: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<(f64, f64)>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        let one = match one {
            Some(one) => one,
            None => takes_one_function(gpu, class, self.counts, self.inputs, self.host)?,
        };
        if !one {
            return Ok(None);
        }
        let n4 = n.pow(4);
        let k = dispatch("n_act⁴", n4)?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&metric, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            metric
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        for (at, x) in [(0, dyall), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let dots = self.read(&part(&acc, 0, 2))?;
        let (xy, yy) = (dots[0], dots[1]);
        Ok((yy > NUMERICAL_ZERO).then(|| (xy / yy, yy)))
    }
}
