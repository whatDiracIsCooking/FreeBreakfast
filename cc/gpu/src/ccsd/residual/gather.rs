//! Gathers the residual phase's rows and sums them with the ladder's, on the
//! host ([`ResidualPhase::gather`], [`ResidualPhase::omega`]) and on gpu0
//! ([`ResidualPhase::gather_rest`], [`ResidualPhase::sum`]).

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::ResidualPhase;

impl ResidualPhase {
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
        for (p, block) in self.tasks() {
            let (i0, ni) = (block.first, block.count);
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
        for (p, block) in self.tasks() {
            let (i0, ni) = (block.first, block.count);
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
}
