//! Holds the stages of [`Tenants::blocks`](super::Tenants::blocks), in the
//! order it runs them.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::strict_index;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;

use super::{Blas, Blocks, GPU0, Operands, Shape, Tenants};
use crate::fock::{self, Matrices};
use crate::hessian::Hessian;
use crate::{OP_N, OP_T, home, nac};

impl<'a> Tenants<'a> {
    /// The sigma set at the active Hamiltonian without its core energy,
    /// then H C and M = Cᵀ H C, M to the host; hands on the reads' end.
    pub(super) fn projected(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        sigma: &mut Sigma<'_>,
        ex: Blas,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Shape {
            a, dim, roots: nr, ..
        } = self.shape;
        let (lr, a2, a4) = (dim * nr, a * a, a.pow(4));
        let Blas { di, ri, .. } = ex;
        let Tenants {
            hc,
            m_roots,
            sigma_scratch,
            h_io,
            h_ham,
            h_m,
            ..
        } = self;
        let (active, sets, roots) = (from.active, from.sets, from.roots);
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // The sigma at the active Hamiltonian without its core energy:
        // h_eff is symmetric and (tu|vw) 8-fold, so the column-major
        // device arrays read as the row-major the sigma takes.
        let io = home(h_io, "integrals' read");
        let io = turn_read!(stream.download(io, &part(&active.1.h_eff, 0, a2))?)?;
        h_ham[..a2].copy_from_slice(&io[..a2]);
        let io = turn_read!(stream.download(io, &part(&active.1.eri, 0, a4))?)?;
        h_ham[a2..a2 + a4].copy_from_slice(&io[..a4]);
        let (h_eff, eri) = h_ham[..a2 + a4].split_at(a2);
        let io = turn_read!(sigma.set_integrals(stream, 0.0, h_eff, eri, io)?)?;
        // H C, and M = Cᵀ H C.
        sigma.apply(
            gpu,
            sets.0,
            sets.1,
            CiLayout::Full,
            &roots,
            &mut part_mut(hc, 0, lr),
            sigma_scratch,
        )?;
        gpu.gemm(
            OP_T, OP_N, ri, ri, di, 1.0, &roots, di, &*hc, di, 0.0, m_roots, ri,
        )?;
        let io = turn_read!(stream.download(io, &*m_roots)?)?;
        h_m.copy_from_slice(&io[..nr * nr]);
        Ok(io)
    }

    /// Each column's κ and D to their tenants and its Θ to the host, D
    /// taken off every root, then Dᵀ H C to the host and P_u = D_u M.
    pub(super) fn columns_apart(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        ex: Blas,
        io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let shape = self.shape;
        let Shape {
            count,
            dim,
            roots: nr,
            k,
            ..
        } = shape;
        let size = shape.size();
        let (lr, nk, theta) = (dim * nr, nr * k, nr * (nr - 1) / 2);
        let Blas { di, ri, nki, .. } = ex;
        let Tenants {
            kappa,
            xs,
            ps,
            hc,
            m_roots,
            overlaps,
            h_theta,
            h_overlaps,
            ..
        } = self;
        let (roots, columns) = (from.roots, from.columns);
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // Each column's κ and D, and its Θ to the host.
        let mut io = io;
        for u in 0..k {
            let at = u * size;
            stream.copy_device(
                &mut part_mut(kappa, u * count, count),
                &part(columns, at, count),
            )?;
            stream.copy_device(
                &mut part_mut(xs, u * lr, lr),
                &part(columns, at + count, lr),
            )?;
            io = turn_read!(stream.download(io, &part(columns, at + count + lr, theta))?)?;
            h_theta[u * theta..][..theta].copy_from_slice(&io[..theta]);
        }
        // D off every root: D −= C (Cᵀ D), over every column at once.
        gpu.gemm(
            OP_T, OP_N, ri, nki, di, 1.0, &roots, di, &*xs, di, 0.0, overlaps, ri,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, nki, ri, -1.0, &roots, di, &*overlaps, ri, 1.0, xs, di,
        )?;
        // Dᵀ H C, nk × n, to the host; P_u = D_u M.
        gpu.gemm(
            OP_T, OP_N, nki, ri, di, 1.0, &*xs, di, &*hc, di, 0.0, overlaps, nki,
        )?;
        for u in 0..k {
            gpu.gemm(
                OP_N,
                OP_N,
                di,
                ri,
                ri,
                1.0,
                &part(&*xs, u * lr, lr),
                di,
                &*m_roots,
                ri,
                0.0,
                &mut part_mut(ps, u * lr, lr),
                di,
            )?;
        }
        io = turn_read!(stream.download(io, &part(&*overlaps, 0, nk * nr))?)?;
        h_overlaps.copy_from_slice(&io[..nk * nr]);
        Ok(io)
    }

    /// A_u and B_u from the host's Θ, M and Dᵀ H C to gpu0, then X = D +
    /// C A and P = D M + C B over every column.
    pub(super) fn rotated(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        ex: Blas,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Shape { roots: nr, k, .. } = self.shape;
        let (nk, theta) = (nr * k, nr * (nr - 1) / 2);
        let Blas { di, ri, nki, .. } = ex;
        let Tenants {
            xs,
            ps,
            ab,
            h_theta,
            h_m,
            h_overlaps,
            ..
        } = self;
        let roots = from.roots;
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // A_u and B_u = A_u M − D_uᵀ H C, each n × n at block u of an
        // n × nk, uploaded side by side.
        let (h_a, h_b) = io[..2 * nr * nk].split_at_mut(nr * nk);
        h_a.fill(0.0);
        for u in 0..k {
            let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
            for ((r, s), value) in pairs.zip(&h_theta[u * theta..][..theta]) {
                h_a[s + nr * (u * nr + r)] = *value;
                h_a[r + nr * (u * nr + s)] = -value;
            }
        }
        for u in 0..k {
            for p in 0..nr {
                for r in 0..nr {
                    let am: f64 = (0..nr)
                        .map(|t| h_a[r + nr * (u * nr + t)] * h_m[t + nr * p])
                        .sum();
                    h_b[r + nr * (u * nr + p)] = am - h_overlaps[(u * nr + r) + nk * p];
                }
            }
        }
        let io = turn_read!(stream.upload(&mut part_mut(ab, 0, 2 * nr * nk), io)?)?;
        // X = D + C A and P = D M + C B, every column at once.
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            nki,
            ri,
            1.0,
            &roots,
            di,
            &part(&*ab, 0, nr * nk),
            ri,
            1.0,
            xs,
            di,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            nki,
            ri,
            1.0,
            &roots,
            di,
            &part(&*ab, nr * nk, nr * nk),
            ri,
            1.0,
            ps,
            di,
        )?;
        Ok(io)
    }

    /// H X, then the Gram matrices Xᵀ (H X) and Xᵀ P to the host.
    pub(super) fn grams(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        sigma: &mut Sigma<'_>,
        ex: Blas,
        io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Shape { roots: nr, k, .. } = self.shape;
        let nk = nr * k;
        let Blas { di, nki, .. } = ex;
        let Tenants {
            xs,
            hx,
            ps,
            gram,
            sigma_scratch,
            h_grams,
            ..
        } = self;
        let sets = from.sets;
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // H X, then the Gram matrices Xᵀ (H X) and Xᵀ P.
        sigma.apply(gpu, sets.0, sets.1, CiLayout::Full, &*xs, hx, sigma_scratch)?;
        let mut io = io;
        for (g, right) in [&*hx, &*ps].into_iter().enumerate() {
            gpu.gemm(
                OP_T, OP_N, nki, nki, di, 1.0, &*xs, di, right, di, 0.0, gram, nki,
            )?;
            io = turn_read!(stream.download(io, &*gram)?)?;
            h_grams[g * nk * nk..][..nk * nk].copy_from_slice(&io[..nk * nk]);
        }
        Ok(io)
    }

    /// The CI block from the host's Gram matrices at 𝒵.
    pub(super) fn ci_block(&self, zeta: &[f64], into: &mut Blocks<'_>) {
        let Shape { roots: nr, k, .. } = self.shape;
        let nk = nr * k;
        let h_grams = &self.h_grams;
        let z = |p: usize, q: usize| z_at(zeta, nr, p, q);
        // The CI block: (column a, root q) at a n + q of the Gram matrices.
        let (xhx, xp) = h_grams[..2 * nk * nk].split_at(nk * nk);
        let at = |g: &[f64], (a, q): (usize, usize), (b, p): (usize, usize)| {
            g[(a * nr + q) + nk * (b * nr + p)]
        };
        for v in 0..k {
            for u in 0..k {
                let mut sum = 0.0;
                for q in 0..nr {
                    for p in 0..nr {
                        sum += z(p, q)
                            * (at(xhx, (u, q), (v, p))
                                - 0.5 * at(xp, (v, q), (u, p))
                                - 0.5 * at(xp, (u, q), (v, p)));
                    }
                }
                into.ci[u + k * v] = sum;
            }
        }
    }

    /// 𝒵 to gpu0 and C 𝒵 into H C's place, which the CI block is done
    /// with.
    pub(super) fn folded_roots(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        ex: Blas,
    ) -> Status {
        let Shape { roots: nr, .. } = self.shape;
        let Blas { di, ri, .. } = ex;
        let Tenants {
            hc, m_roots, h_io, ..
        } = self;
        let roots = from.roots;
        let z = |p: usize, q: usize| z_at(from.zeta, nr, p, q);
        let gpu = held.gpu(GPU0);
        let mut io = home(h_io, "𝒵's upload");
        for q in 0..nr {
            for p in 0..nr {
                io[p + nr * q] = z(p, q);
            }
        }
        let io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(m_roots, 0, nr * nr), io)?
        )?;
        gpu.gemm(
            OP_N, OP_N, di, ri, ri, 1.0, &roots, di, &*m_roots, ri, 0.0, hc, di,
        )?;
        *h_io = Some(io);
        Ok(())
    }

    /// The orbital–CI block's gradients, a column at a time: R_u = Σ_q
    /// T((X_u)_q, (C 𝒵)_q) summed on the host, and g(R_u) − g(0) at it.
    pub(super) fn transition_gradients(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
    ) -> Status {
        let Shape {
            m,
            nc,
            a,
            count,
            dim,
            roots: nr,
            k,
            ..
        } = self.shape;
        let (lr, a2, a4) = (dim * nr, a * a, a.pow(4));
        let Tenants {
            xs,
            hc,
            matrices,
            fock_scratch,
            transition,
            rdm_scratch,
            gradients,
            h_io,
            h_transition,
            ..
        } = self;
        let Operands {
            manager,
            dims,
            basis,
            sets,
            h,
            c,
            active,
            ..
        } = *from;
        for u in 0..k {
            let gpu = held.gpu(GPU0);
            let stream = gpu.stream();
            let mut io = home(h_io, "R_u's reads");
            h_transition.fill(0.0);
            for q in 0..nr {
                let (mut gamma, mut gamma2) = split_at_mut(&mut *transition, a2);
                rdm::trans_rdm12(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &part(&*xs, u * lr + q * dim, dim),
                    &part(&*hc, q * dim, dim),
                    &mut gamma,
                    &mut gamma2,
                    rdm_scratch,
                )?;
                io = turn_read!(stream.download(io, &part(&*transition, 0, a2 + a4))?)?;
                for (sum, value) in h_transition.iter_mut().zip(&io[..a2 + a4]) {
                    *sum += value;
                }
            }
            io[..a2 + a4].copy_from_slice(&h_transition[..a2 + a4]);
            let io = turn_read!(stream.upload(&mut part_mut(transition, 0, a2 + a4), io)?)?;
            let [inactive, active_fock, generalized, gradient] = &mut *matrices;
            let mut fock_at = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active_fock, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let (_, io) = fock::build(
                manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                active,
                (part(&*transition, 0, a2), part(&*transition, a2, a4)),
                (&mut *fock_scratch, io),
                &mut fock_at,
            )?;
            *h_io = Some(io);
            nac::transition_gradient(
                held.gpu(GPU0),
                (m, nc),
                &fock_at.inactive,
                &fock_at.gradient,
                &mut part_mut(gradients, u * count, count),
            )?;
        }
        Ok(())
    }

    /// The orbital block's operator at ζ's RDMs, then at zero ones, each
    /// on κ, one store after the other.
    pub(super) fn orbital_products(&mut self, from: &Operands<'_>, held: &mut Held<'_>) -> Status {
        let Shape {
            m, nc, a, count, k, ..
        } = self.shape;
        let (a2, a4) = (a * a, a.pow(4));
        let Tenants {
            kappa,
            products,
            matrices,
            fock_scratch,
            store,
            zero,
            h_io,
            ..
        } = self;
        let Operands {
            manager,
            dims,
            basis,
            h,
            c,
            active,
            folded,
            ..
        } = *from;
        held.gpu(GPU0).stream().zero(zero)?;
        let indices: Vec<usize> = (0..k).collect();
        for (rdms, product) in [folded, (part(&*zero, 0, a2), part(&*zero, a2, a4))]
            .into_iter()
            .zip(products.iter_mut())
        {
            let [inactive, active_fock, generalized, gradient] = &mut *matrices;
            let mut fock_at = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active_fock, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let io = home(h_io, "Fock's read");
            let (_, io) = fock::build(
                manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                active,
                rdms,
                (&mut *fock_scratch, io),
                &mut fock_at,
            )?;
            let (mut operator, io) = Hessian::new(
                manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                active.1,
                rdms,
                &fock_at,
                (&mut *store, io),
            )?;
            *h_io = Some(io);
            operator.apply(
                held,
                &indices,
                &part(&*kappa, 0, count * k),
                &mut part_mut(product, 0, count * k),
                false,
            )?;
        }
        Ok(())
    }

    /// The orbital and orbital–CI blocks into `into` from their products
    /// on gpu0; hands back the products' largest |element|.
    pub(super) fn contracted(
        &mut self,
        held: &mut Held<'_>,
        ex: Blas,
        into: &mut Blocks<'_>,
    ) -> Result<f64> {
        let Shape { count, k, .. } = self.shape;
        let Blas { ki, ci, .. } = ex;
        let Tenants {
            kappa,
            products,
            gram,
            matrices,
            gradients,
            h_io,
            ..
        } = self;
        let gpu = held.gpu(GPU0);
        let [at_zeta, at_zero] = &*products;
        // The orbital block's two products κ_uᵀ H(γ^ζ, Γ^ζ) κ_v and κ_uᵀ H(0)
        // κ_v side by side in the Gram matrix's place, read and subtracted
        // on the host; then the orbital–CI block's κ_uᵀ (g(R_v) − g(0)) and
        // κ_uᵀ g(0), g(0) the zero RDMs' gradient the operator's last Fock
        // build left, summed both ways round on the host. Each product's
        // largest is the scale the blocks' round-off is of.
        let (mut out, mut rest) = split_at_mut(gram, k * k);
        let mut cross = part_mut(&mut rest, 0, k * k);
        gpu.gemm(
            OP_T, OP_N, ki, ki, ci, 1.0, &*kappa, ci, at_zeta, ci, 0.0, &mut out, ki,
        )?;
        gpu.gemm(
            OP_T, OP_N, ki, ki, ci, 1.0, &*kappa, ci, at_zero, ci, 0.0, &mut cross, ki,
        )?;
        let io = home(h_io, "orbital blocks' read");
        let io = turn_read!(gpu.stream().download(io, &part(&*gram, 0, 2 * k * k))?)?;
        let (k2, mut scale) = (k * k, 0.0_f64);
        for at in 0..k2 {
            let (with, without) = (io[at], io[k2 + at]);
            into.orbital[at] = with - without;
            scale = scale.max(with.abs()).max(without.abs());
        }
        let (mut out, mut rest) = split_at_mut(gram, k * k);
        let mut cross = part_mut(&mut rest, 0, k);
        let g_zero = part(&matrices[3], 0, count);
        gpu.gemm(
            OP_T,
            OP_N,
            ki,
            ki,
            ci,
            1.0,
            &*kappa,
            ci,
            &*gradients,
            ci,
            0.0,
            &mut out,
            ki,
        )?;
        gpu.gemm(
            OP_T, OP_N, ki, 1, ci, 1.0, &*kappa, ci, &g_zero, ci, 0.0, &mut cross, ki,
        )?;
        let io = turn_read!(gpu.stream().download(io, &part(&*gram, 0, k2 + k))?)?;
        for u in 0..k {
            for v in 0..k {
                let (uv, vu, zero) = (io[u + k * v], io[v + k * u], io[k2 + u]);
                into.orbital_ci[u + k * v] = uv + vu;
                scale = scale.max((uv + zero).abs()).max(zero.abs());
            }
        }
        *h_io = Some(io);
        Ok(scale)
    }
}

/// 𝒵 at `(p, q)` from `zeta`, symmetric with a zero diagonal over `nr`
/// roots.
fn z_at(zeta: &[f64], nr: usize, p: usize, q: usize) -> f64 {
    let (low, high) = (p.min(q), p.max(q));
    if low == high {
        return 0.0;
    }
    // Pair (low, high)'s place in r < s order.
    zeta[strict_index(nr, low, high)]
}
