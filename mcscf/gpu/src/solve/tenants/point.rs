//! Evaluates a point of the loop and steps from it: the integrals, the CI,
//! the RDMs, the energy and the gradient, TRAH's step and the rotation.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::solver::{MAX_ITERATIONS, Roots};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
#[cfg(doc)]
use fb_integrals::df_eri::EriManager;
use fb_orbital_opt::trah::{Newton, Scaled};
use fb_recipes::LinearOperator;
use fb_recipes::davidson::Preconditioner;

use super::{Operands, Over, Point, Start, Tenants};
use crate::fock::{self, Matrices};
use crate::hessian::Hessian;
use crate::relaxed_hessian::{RelaxedHessian, ResponseCounts};
use crate::solve::{
    CURVATURE_DOMINANCE, CUT_FRACTION, DIAGONAL_FLOOR, GPU0, Iteration, Solution, micro_norm,
    response_tolerance_for,
};
use crate::{OP_N, as_i32, home, rotation};

/// A step's Davidson: the eigenpair, the columns of H̃ applied, the CI
/// response's counts and its stop.
pub(super) struct Step {
    pub(super) newton: Newton,
    pub(super) products: usize,
    pub(super) response: ResponseCounts,
    pub(super) tolerance: f64,
}

impl<'t> Tenants<'t> {
    /// The active-space integrals at `c` into the tenants, and h_eff and
    /// (tu|vw) read once into `sigma`; E_core.
    pub(super) fn integrals(
        &mut self,
        over: &Over<'_>,
        held: &mut Held<'_>,
        c: &impl DeviceSlice<f64>,
        sigma: &mut Sigma,
    ) -> Result<f64> {
        let _scope = scope!("integrals");
        let s = self.shape;
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let e_core = {
            let (h_eff, eri) = split_at_mut(&mut self.integrals, a2);
            let mut into = ActiveSpaceInto {
                h_eff,
                eri,
                ppaa: part_mut(&mut self.ppaa, 0, m * m * a2),
                papa: part_mut(&mut self.papa, 0, m * m * a2),
            };
            over.manager.active_space(
                over.dims,
                over.basis,
                held,
                (over.h, part(c, 0, n * m), m),
                (s.n_core, a),
                over.e_nuc,
                (&mut self.active_space, &mut self.h_slab),
                &mut into,
            )?
        };
        // (tu|vw) column-major is its row-major (wv|ut), the same element
        // by the 8-fold symmetry, and h_eff is symmetric.
        let stream = held.gpu(GPU0).stream();
        let host = home(&mut self.h_integrals, "integrals");
        let host = turn_read!(stream.download(host, &part(&self.integrals, 0, a2 + a4))?)?;
        let (h_eff, eri) = host.split_at(a2);
        let staging = home(&mut self.h_staging, "staging");
        let staging = turn_read!(sigma.set_integrals(stream, e_core, h_eff, eri, staging)?)?;
        self.h_staging = Some(staging);
        self.h_integrals = Some(host);
        Ok(e_core)
    }

    /// The CI at `run`'s C to `tolerance` from `start` into its vectors, then
    /// [`Self::evaluate`]. [`Start::Last`] copies the roots in the vectors
    /// into the start's tenant first; [`Start::Guess`] sets dynamic
    /// weights from the CI's energies.
    pub(super) fn point<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, '_, C, V>,
        e_core: f64,
        tolerance: f64,
        start: Start<'_>,
    ) -> Result<Point>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let block = self.shape.dim * self.shape.roots;
        let first = matches!(start, Start::Guess(_));
        let start = match start {
            Start::Guess(guess) => guess,
            Start::Last => {
                let last = &mut self.start;
                (run.held.gpu(GPU0).stream()).copy_device(last, &part(&*run.vectors, 0, block))?;
                Some(part(&*last, 0, block))
            }
        };
        let ci = scope!("ci");
        let roots = self.solving.solve(
            run.held,
            run.sigma,
            run.over.sets,
            (tolerance, MAX_ITERATIONS),
            start,
            &mut part_mut(&mut *run.vectors, 0, block),
        )?;
        drop(ci);
        if let (true, Some(d)) = (first, run.over.dynamic) {
            run.over.weights = d.weights(&roots.energies);
        }
        self.evaluate(run, e_core, roots)
    }

    /// The weighted RDMs of `roots`, in `run`'s vectors, at the held weights,
    /// the Fock matrices, the energy and g at its C, and ‖g‖ read.
    pub(super) fn evaluate<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, '_, C, V>,
        e_core: f64,
        roots: Roots,
    ) -> Result<Point>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let (over, held) = (&run.over, &mut *run.held);
        let (c, vectors) = (&*run.c, &*run.vectors);
        let s = self.shape;
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let block = s.dim * s.roots;
        let Tenants {
            integrals,
            ppaa,
            papa,
            gammas,
            fock_matrices,
            fock,
            rdm,
            h_fock,
            h_gradient,
            ..
        } = self;
        let _scope = scope!("fock");
        let (mut gamma, mut gamma2) = split_at_mut(gammas, a * a);
        rdm::rdm12(
            held.gpu(GPU0),
            over.sets,
            CiLayout::Full,
            &over.weights,
            &part(vectors, 0, block),
            &mut gamma,
            &mut gamma2,
            rdm,
        )?;
        let into = active_space_into(integrals, ppaa, papa, m, a);
        let mut matrices = matrices(fock_matrices, m, s.count);
        let (energy, host) = fock::build_with_subspaces(
            over.manager,
            (over.dims, over.basis),
            held,
            (over.h, part(c, 0, n * m), m),
            &s.pairs,
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (fock, home(h_fock, "energy")),
            &mut matrices,
        )?;
        *h_fock = Some(host);
        let g = home(h_gradient, "gradient");
        let g = turn_read!(held.gpu(GPU0).stream().download(g, &matrices.gradient)?)?;
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        *h_gradient = Some(g);
        Ok(Point {
            energy,
            norm,
            roots,
        })
    }

    /// TRAH's macro-iteration at `run`'s C: H at the point and its diagonal, the
    /// preconditioner uploaded, H̃ over the roots in its vectors, its
    /// response to [`response_tolerance_for`] of the point's ‖g‖, and the
    /// Davidson over its augmented Hessian; the eigenpair, the columns of
    /// H̃ applied, the response's counts and its stop.
    pub(super) fn newton<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, 't, C, V>,
        point: &Point,
    ) -> Result<Step>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let (over, held) = (&run.over, &mut *run.held);
        let (sigma, response) = (&*run.sigma, &mut *run.response);
        let (c, vectors) = (&*run.c, &*run.vectors);
        let conv_tol_grad = run.options.conv_tol_grad;
        let _scope = scope!("step");
        let s = self.shape;
        let tolerance = response_tolerance_for(self.response_share, point.norm);
        // Dynamic weights' tail is their fixed point's, which a tighter step
        // does not speed up: TRAH's own stop there.
        let tail = match over.dynamic {
            Some(_) => 0.0,
            None => self.micro_tail,
        };
        let micro = micro_norm(tail, point.norm, conv_tol_grad);
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let block = s.dim * s.roots;
        let Tenants {
            responding,
            trah,
            integrals,
            ppaa,
            papa,
            gammas,
            fock_matrices,
            store,
            h_hessian,
            ..
        } = self;
        let into = active_space_into(integrals, ppaa, papa, m, a);
        let fock = matrices(fock_matrices, m, s.count);
        let (hessian, host) = Hessian::with_subspaces(
            over.manager,
            (over.dims, over.basis),
            held,
            (over.h, part(c, 0, n * m), m),
            &s.pairs,
            &into,
            (part(&*gammas, 0, a2), part(&*gammas, a2, a4)),
            &fock,
            (store, home(h_hessian, "Hessian")),
        )?;
        // H's diagonal on the host, the Davidson's shifted
        // preconditioner's: kept here until the solve, then home.
        let diagonal = host;
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (sigma, response),
            over.sets,
            (
                &point.roots.energies,
                &over.weights,
                part(vectors, 0, block),
            ),
            (
                part(&fock.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a2),
                part(&into.papa, 0, m * m * a2),
            ),
            responding,
        )?
        .response_tolerance(tolerance);
        // The step's first product harvests its response's deflation, and
        // every later one is deflated (the module's 6.).
        relaxed.deflate();
        let mut products = 0;
        let mut counted = |held: &mut Held<'_>,
                           columns: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool| {
            products += columns.len();
            relaxed.apply(held, columns, input, output, fp32)
        };
        let gradient = part(&fock.gradient, 0, s.count);
        let newton = trah.solve(
            held,
            "mcscf: TRAH",
            &mut counted,
            (
                &gradient,
                Preconditioner::Shifted(&diagonal[..s.count], DIAGONAL_FLOOR),
            ),
            micro,
        );
        *h_hessian = Some(diagonal);
        let newton = newton?;
        Ok(Step {
            newton,
            products,
            response: relaxed.counts(),
            tolerance,
        })
    }

    /// The negative-curvature cut of `step`, TRAH's at `radius` from
    /// `newton`'s subspace ([`Tenants::negative_curvature_cut`]); `agreed`,
    /// whether the last accepted step's change was within
    /// `TRUST_AGREEMENT` of its model's.
    pub(super) fn cut(
        &mut self,
        held: &mut Held<'_>,
        cycle: usize,
        newton: &Newton,
        step: Scaled,
        radius: f64,
        agreed: bool,
    ) -> Result<Scaled> {
        let short = CUT_FRACTION * radius;
        if step.length <= short {
            return Ok(step);
        }
        let count = self.shape.count;
        // u, the Ritz vector's tail, into H's diagonal's host end, free
        // until the next step's Hessian; gᵀx = t gᵀu against the point's g.
        let u = home(&mut self.h_hessian, "step");
        let u = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(u, &part(&self.trah.vectors, 1, count))?
        )?;
        let g = home(&mut self.h_gradient, "gradient");
        let slope = step.t
            * g[..count]
                .iter()
                .zip(&u[..count])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        self.h_hessian = Some(u);
        self.h_gradient = Some(g);
        let curvature = 2.0 * (step.predicted - slope);
        if curvature < 0.0 && (!agreed || -0.5 * curvature > CURVATURE_DOMINANCE * slope.abs()) {
            let cut = self.trah.within(held.gpu(GPU0), newton, short)?;
            log::debug!(
                "mcscf: macro {cycle}: negative curvature {curvature:.3e} against g.x \
                 {slope:.3e}, the step {:.3e} cut to {:.3e}",
                step.length,
                cut.length
            );
            return Ok(cut);
        }
        Ok(step)
    }

    /// `c = C_accepted exp(κ(t u))`, u the tail of TRAH's Ritz vector.
    pub(super) fn rotate(
        &mut self,
        held: &mut Held<'_>,
        t: f64,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let _scope = scope!("rotation");
        let pairs = self.shape.pairs;
        let (n, m) = (self.shape.n_ao, self.shape.n_mo);
        let gpu = held.gpu(GPU0);
        // In range: `Pairs::new`'s n_mo² and C's contract.
        let (ni, mi) = (as_i32(n)?, as_i32(m)?);
        let Tenants {
            trah,
            c_accepted,
            kappa,
            exp,
            rotation: scratch,
            info,
            h_rotation,
            h_info,
            ..
        } = self;
        // κ(u) into exp's tenant, then t κ(u) into κ's.
        pairs.unpack(gpu, &part(&trah.vectors, 1, pairs.count()), exp)?;
        gpu.geam(OP_N, OP_N, mi, mi, t, &*exp, mi, 0.0, &*exp, mi, kappa, mi)?;
        let (up, flag) = rotation::exp(
            gpu,
            m,
            &*kappa,
            scratch,
            info,
            home(h_rotation, "rotation"),
            home(h_info, "rotation flag"),
            exp,
        )?;
        *h_info = Some(flag);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            mi,
            1.0,
            &*c_accepted,
            ni,
            &*exp,
            mi,
            0.0,
            &mut part_mut(c, 0, n * m),
            ni,
        )?;
        *h_rotation = Some(turn_read!(up)?);
        Ok(())
    }

    /// The solution at a converged `point`, with the loop's `iterations`: each
    /// root's γ, and the weighted γ and Γ, read in one wait.
    pub(super) fn solution<C, V>(
        &mut self,
        run: Operands<'_, '_, '_, '_, C, V>,
        point: Point,
        iterations: Vec<Iteration>,
    ) -> Result<Solution>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let Operands {
            over,
            held,
            sigma,
            vectors,
            ..
        } = run;
        let ((alpha, beta), weights) = (over.sets, over.weights);
        let vectors = &*vectors;
        let s = self.shape;
        let (a, r, dim) = (s.n_act, s.roots, s.dim);
        let (a2, a4) = (a * a, a.pow(4));
        let gpu = held.gpu(GPU0);
        for root in 0..r {
            sigma.rdm1(
                gpu,
                alpha,
                beta,
                CiLayout::Full,
                &part(vectors, root * dim, dim),
                &mut part_mut(&mut self.root_gammas, root * a2, a2),
                &mut self.rdm1,
            )?;
        }
        let on = gpu.stream();
        let out = home(&mut self.h_out, "solution");
        let roots = home(&mut self.h_roots, "roots' γ");
        let read = on
            .download(out, &part(&self.gammas, 0, a2 + a4))?
            .join(on.download(roots, &part(&self.root_gammas, 0, r * a2))?)?;
        let (out, roots) = turn_read!(read)?;
        let solution = Solution {
            roots: point.roots,
            energy: point.energy,
            gradient_norm: point.norm,
            gamma: out[..a2].to_vec(),
            gamma2: out[a2..a2 + a4].to_vec(),
            root_gammas: roots[..r * a2].to_vec(),
            weights,
            iterations,
        };
        self.h_out = Some(out);
        self.h_roots = Some(roots);
        Ok(solution)
    }
}

/// The integrals' tenants as [`EriManager::active_space`] takes and
/// leaves them.
fn active_space_into<'t>(
    integrals: &'t mut DeviceScratch<'_, f64>,
    ppaa: &'t mut DeviceScratch<'_, f64>,
    papa: &'t mut DeviceScratch<'_, f64>,
    m: usize,
    a: usize,
) -> ActiveSpaceInto<'t> {
    let (h_eff, rest) = split_at_mut(integrals, a * a);
    ActiveSpaceInto {
        h_eff,
        eri: rest,
        ppaa: part_mut(ppaa, 0, m * m * a * a),
        papa: part_mut(papa, 0, m * m * a * a),
    }
}

/// F^I, F^A, F and g over their tenants.
fn matrices<'t>(t: &'t mut [DeviceScratch<'_, f64>; 4], m: usize, count: usize) -> Matrices<'t> {
    let [inactive, active, generalized, gradient] = t;
    Matrices {
        inactive: part_mut(inactive, 0, m * m),
        active: part_mut(active, 0, m * m),
        generalized: part_mut(generalized, 0, m * m),
        gradient: part_mut(gradient, 0, count),
    }
}
