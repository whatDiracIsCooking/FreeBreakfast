//! The shifted preconditioner's corrections, both solves' step 2'.

#![forbid(unsafe_code)]

use fb_core::error_handling::Result;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, LEFT, part, part_mut};
use fb_core_gpu::turn_read;

use super::{Eigensolver, Preconditioner, Problem, Turn};

impl<'a> Eigensolver<'a> {
    /// Step 2': the shifted preconditioner's corrections, at this
    /// iteration's θ, in a turn of their own. Nothing, `h` handed back,
    /// under a fixed preconditioner.
    ///
    /// `(d − θ_j)⁻¹`, held off zero at `floor`, is formed on the host,
    /// uploaded and applied a column a pair, and the corrections' norms
    /// and Gram matrix are read with the upload.
    ///
    /// # Panics
    /// If the layout has no shifted tenants (the solve's contract), or an
    /// earlier solve's read failed, which took the shift's host end.
    pub(super) fn shifted_corrections(
        &mut self,
        gpu: &GpuResources,
        problem: &Problem<'_>,
        turn: &mut Turn,
        h: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Preconditioner::Shifted(d, floor) = problem.diagonal else {
            return Ok(h);
        };
        let (n, k, at_t) = (self.n, turn.k, turn.at_t);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, or Davidson::nonsymmetric's"
        )]
        let ni = n as i32;
        let p = self
            .shift
            .as_mut()
            .expect("a shifted solve has the layout's shifted tenants");
        let mut h_p = self
            .h_shift
            .take()
            .expect("the shift's host end is home: no earlier read failed");
        for j in 0..k {
            for (to, &di) in h_p[n * j..n * (j + 1)].iter_mut().zip(&d[..n]) {
                let e = di - turn.lambda[j];
                *to = 1.0 / e.abs().max(floor).copysign(e);
            }
        }
        let up = gpu.stream().upload(&mut part_mut(p, 0, n * k), h_p)?;
        for j in 0..k {
            gpu.dgmm(
                LEFT,
                ni,
                1,
                &part(&self.t, n * j, n),
                ni,
                &part(&*p, n * j, n),
                &mut part_mut(&mut self.w, n * j, n),
                ni,
            )?;
        }
        if let Some(keep) = problem.keep {
            keep(gpu, &mut part_mut(&mut self.w, 0, n * k))?;
        }
        self.corrections(gpu, turn)?;
        let read = gpu
            .stream()
            .download(h, &part(&self.scalars, 0, turn.at_l))?
            .join(up)?;
        let (h, h_p) = turn_read!(read)?;
        self.h_shift = Some(h_p);
        turn.t2.copy_from_slice(&h[at_t..at_t + k]);
        turn.read_gram(&h);
        Ok(h)
    }
}
