//! The turn on gpu0, after its J/K call: F and its energy, the residual,
//! the DIIS step and the Roothaan step; the guess's factor before the
//! first, and the converged turn's published orbitals after the last.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::scope;
use fb_recipes::congruence;
use fb_recipes::diis::{DiisTurn, Spins};

use crate::driver::Tenants;
use crate::open::{
    Occupations, OpenBlock, Pass, PassSums, PyscfFock, RoothaanScratch, canonical_open, pyscf_fock,
    roothaan_fock, spin_densities, spin_fock,
};
use crate::roothaan::{Roothaan, closed_density, roothaan};
use crate::{LEFT, OP_N, OP_T, RIGHT, blas_dims};

/// What the host decided for one turn.
#[derive(Clone, Copy)]
pub(crate) struct Turn {
    pub(crate) n: usize,
    pub(crate) n_alpha: usize,
    pub(crate) n_beta: usize,
    /// What the turn's J/K call was given.
    pub(crate) pass: Pass,
    /// The DIIS step's column, held pairs and scale.
    pub(crate) diis: DiisTurn,
}

impl Turn {
    /// The turn's occupations.
    fn occupations(&self) -> Occupations {
        Occupations {
            n: self.n,
            alpha: self.n_alpha,
            beta: self.n_beta,
        }
    }
}

impl Tenants<'_> {
    /// The guess's eigensolve, `D = U diag(w) Uᵀ`: D into the carried
    /// density, U over t1 and w into the orbital energies, which the first
    /// Roothaan step overwrites.
    pub(crate) fn guess_eigen(
        &mut self,
        gpu: &GpuResources,
        n: usize,
        guess: &DeviceBuf<f64>,
    ) -> Status {
        gpu.stream().copy_device(&mut *self.d, guess)?;
        gpu.stream().copy_device(&mut self.t1, guess)?;
        gpu.syevd(
            n,
            &mut self.t1,
            &mut *self.epsilon,
            &mut self.work,
            &mut self.info,
        )
    }

    /// The guess's factor from its eigensolve, over the last `rank`
    /// eigenvalues, each above `floor`: `Y = U_tail diag((w/2)^(1/2))`
    /// into C's first `rank` columns.
    pub(crate) fn guess_factor(
        &mut self,
        gpu: &GpuResources,
        n: usize,
        rank: usize,
        floor: f64,
    ) -> Status {
        let first = n - rank;
        let [ni, ri] = blas_dims([n, rank])?;
        // (w/2)^(1/2) as (w/2) (w/2)^(-1/2), over the kept tail, in F's
        // and t2's heads, then into ε's head; Y = U_tail diag of it,
        // into C's first `rank` columns.
        let tail = part(&*self.epsilon, first, rank);
        let (mut half, mut root) = (
            part_mut(&mut self.t2, 0, rank),
            part_mut(&mut self.f, 0, rank),
        );
        gpu.geam(
            OP_N, OP_N, ri, 1, 0.5, &tail, ri, 0.0, &tail, ri, &mut half, ri,
        )?;
        gpu.stream().copy_device(&mut root, &half)?;
        fb_recipes::inverse_sqrt(gpu, &mut root, 0.5 * floor)?;
        let mut weights = part_mut(&mut *self.epsilon, 0, rank);
        gpu.dgmm(LEFT, ri, 1, &half, ri, &root, &mut weights, ri)?;
        gpu.dgmm(
            RIGHT,
            ni,
            ri,
            &part(&self.t1, first * n, n * rank),
            ni,
            &part(&*self.epsilon, 0, rank),
            &mut part_mut(&mut *self.c, 0, n * rank),
            ni,
        )
    }

    /// F and its energy after the J/K call, on gpu0's stream: a closed
    /// shell's `F = H + (J − K/2)`, the pass's one sum in J's tenant, and
    /// `tr(D (H + F))/2`; an open shell's spin Fock matrices, their energy
    /// and the Roothaan matrix, its scratch the pass's J and K and what the
    /// residual overwrites after it. Then the residual
    /// `e = Xᵀ (F D S − S D F) X` and `‖e‖²`: the turn's first stage, a
    /// GDM turn's too.
    pub(crate) fn fock(&mut self, gpu: &GpuResources, n: usize, pass: Pass) -> Status {
        let Tenants {
            s,
            h,
            x,
            d,
            j,
            k,
            f,
            f_ortho,
            error,
            t1,
            t2,
            scalars,
            open,
            ..
        } = self;
        let (s, h, x, d) = (*s, *h, *x, &**d);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "layout's refusal of an n² past the i32"
        )]
        let (ni, n2i) = (n as i32, (n * n) as i32);
        if let Some(o) = open.as_mut() {
            spin_fock(
                gpu,
                n,
                pass,
                PassSums {
                    h,
                    ga: &*j,
                    gb: &*k,
                    d,
                },
                o,
                &mut part_mut(scalars, 0, 1),
            )?;
            roothaan_fock(
                gpu,
                n,
                s,
                [&o.fa, &o.fb, &o.da, &o.db, &o.identity],
                RoothaanScratch {
                    fc: j,
                    fo_half: k,
                    pc: &mut o.j2,
                    po: &mut o.k2,
                    pv: t1,
                    a: f_ortho,
                    work: t2,
                },
                f,
            )?;
        } else {
            // F = H + (J - K/2), the pass's one sum in J's tenant.
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, &*j, ni, f, ni)?;
            // E_electronic = tr(D (H + F)) / 2, a dot of two n² vectors.
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, &*f, ni, t1, ni)?;
            gpu.gemv(
                OP_T,
                n2i,
                1,
                0.5,
                &*t1,
                n2i,
                d,
                0.0,
                &mut part_mut(scalars, 0, 1),
            )?;
        }
        // e = Xᵀ (F D S - S D F) X: with M = F D S, M - Mᵀ.
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*f, ni, d, ni, 0.0, t1, ni)?;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*t1, ni, s, ni, 0.0, t2, ni)?;
        gpu.geam(OP_N, OP_T, ni, ni, 1.0, &*t2, ni, -1.0, &*t2, ni, t1, ni)?;
        // X is symmetric, so Xᵀ (M - Mᵀ) X is X ((M - Mᵀ) X).
        let x_n = (OP_N, x);
        congruence(gpu, (n, n, n, n), x_n, &*t1, x_n, (1.0, 0.0), t2, error)?;
        gpu.gemv(
            OP_T,
            n2i,
            1,
            1.0,
            &*error,
            n2i,
            &*error,
            0.0,
            &mut part_mut(scalars, 1, 1),
        )
    }

    /// The turn after its J/K call, on gpu0's stream: F and its energy,
    /// the residual and its norm ([`Self::fock`]), the DIIS step, and the
    /// Roothaan step on the extrapolation, which leaves the next C and D.
    /// Each is a stage of the caller's step, `fock`, `diis`, `eigensolve`
    /// and `density`, ended over gpu0's stream
    /// ([`Scope::end`](fb_core_gpu::flow::Scope::end)).
    pub(crate) fn turn(&mut self, gpu: &GpuResources, t: &Turn) -> Status {
        let n = t.n;
        let stage = scope!("fock");
        self.fock(gpu, n, t.pass)?;
        stage.end([gpu.stream()])?;
        let stage = scope!("diis");
        let Tenants {
            x,
            c,
            epsilon,
            d,
            f,
            f_star,
            f_ortho,
            error,
            t1,
            scalars,
            diis,
            work,
            info,
            open,
            ..
        } = self;
        let x = *x;
        let (c, epsilon, d) = (&mut **c, &mut **epsilon, &mut **d);

        // The DIIS step: F* from F and the residual.
        let energy = part(scalars, 0, 1);
        match open.as_ref() {
            // The energy half's: the spin densities and Fock matrices.
            Some(o) => diis.extrapolate(
                gpu,
                n * n,
                t.diis,
                (&*f, &*error),
                (Spins::Open([&o.da, &o.db], [&o.fa, &o.fb]), &energy),
                f_star,
            ),
            None => diis.extrapolate(
                gpu,
                n * n,
                t.diis,
                (&*f, &*error),
                (Spins::Closed(&*d), &energy),
                f_star,
            ),
        }?;
        stage.end([gpu.stream()])?;

        // The Roothaan step on the extrapolation: the next D.
        let stage = scope!("eigensolve");
        roothaan(
            gpu,
            n,
            Roothaan {
                f: &*f_star,
                x,
                t: t1,
                f_ortho,
                epsilon,
                work,
                info,
                c,
            },
        )?;
        stage.end([gpu.stream()])?;
        let stage = scope!("density");
        match open.as_mut() {
            Some(o) => spin_densities(gpu, t.occupations(), &*c, o, d),
            None => closed_density(gpu, n, t.n_beta, &*c, d),
        }?;
        stage.end([gpu.stream()])
    }

    /// The converged turn's last work, on gpu0's stream: the orbitals of F
    /// as built, not of the extrapolation, their density, an open
    /// shell's published open block and PySCF's Fock matrix, and each
    /// orbital's sign by [`fb_recipes::orient_columns`].
    pub(crate) fn publish(&mut self, gpu: &GpuResources, t: &Turn) -> Status {
        let n = t.n;
        if let (Some(o), Some(fock)) = (self.open.as_ref(), self.fock.as_mut()) {
            // PySCF's Roothaan matrix at this build's densities, from F
            // as built and its Po, before either is overwritten.
            pyscf_fock(
                gpu,
                n,
                o,
                PyscfFock {
                    f: &self.f,
                    po: &o.k2,
                    t1: &mut self.t1,
                    t2: &mut self.t2,
                    out: &mut **fock,
                },
            )?;
        }
        roothaan(
            gpu,
            n,
            Roothaan {
                f: &self.f,
                x: self.x,
                t: &mut self.t1,
                f_ortho: &mut self.f_ortho,
                epsilon: &mut *self.epsilon,
                work: &mut self.work,
                info: &mut self.info,
                c: &mut *self.c,
            },
        )?;
        match self.open.as_mut() {
            Some(o) => {
                spin_densities(gpu, t.occupations(), &*self.c, o, &mut *self.d)?;
                // Fc of this build is still in J's tenant.
                canonical_open(
                    gpu,
                    n,
                    o,
                    OpenBlock {
                        n_alpha: t.n_alpha,
                        n_beta: t.n_beta,
                        fc: &self.j,
                        work: &mut self.work,
                        c: &mut *self.c,
                        epsilon: &mut *self.epsilon,
                    },
                )
            }
            None => closed_density(gpu, n, t.n_beta, &*self.c, &mut *self.d),
        }?;
        // Each orbital's sign by the recipes' convention, not syevd's,
        // which follows round-off from run to run; D, formed above, has
        // no sign to take.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "layout's refusal of an n² past the i32"
        )]
        let ni = n as i32;
        fb_recipes::orient_columns(gpu, ni, ni, &mut *self.c, ni)
    }
}
