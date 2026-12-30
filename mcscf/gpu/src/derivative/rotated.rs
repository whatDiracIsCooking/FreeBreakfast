//! Walks one run of atoms at the K-rotated densities: F^\[x\]'s derivative
//! along an orbital rotation.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};

use super::assembly::{Focks, Orbitals, assemble};
use super::device::{Carry, fock_carry, host, pair_symmetrized, read};
use super::{GPU0, Point, Rotation, Tenants};
#[cfg(doc)]
use super::{Spans, Stacks, least};
use crate::{OP_N, OP_T, as_i32, as_i64};

impl Tenants<'_> {
    /// F^\[x\] at the K-rotated densities for the nuclear coordinates of
    /// the run `atoms`, into `fock_rotated` (`n_mo²` a coordinate, as
    /// [`Stacks::fock`]): the derivative of F^\[x\] along the orbital
    /// rotation C → C (1 + ε K) at fixed MO-basis RDMs with F's outer
    /// index held (L_xy's z_o part, `docs/casscf_hessian.md`, "The
    /// state-averaged Hessian"; the rotated densities of
    /// `cpp-final:src/mcscf/derivative`). `kappa` is K, antisymmetric `n_mo × n_mo` on gpu0
    /// (column-major, C's columns); `h_x` the run's first derivatives of h,
    /// as [`Self::run`]'s `ao.1`; `m1` and `point` as [`Self::run`]'s, at the
    /// weights whose RDMs the rotation moves (a state average's for L_xy's
    /// z_o part). With `C̃ = C K` and the columns as F^\[x\]'s:
    ///
    /// | Piece | How |
    /// |---|---|
    /// | `F^I_L = F^I^x K + Cᵀ G^x[dD_c] C` | `dD_c = 2 (C̃_c C_cᵀ + C_c C̃_cᵀ)`, half [`EriManager::jk_derivative`]'s G^x at the two factors `L = [P₊ P₋]`, `R = [P₊ −P₋]`, `P± = C_core ± C̃_core`, at once: `D(P₊) − D(P₋)` of the closed-shell `2 P Pᵀ`, an identity of the bilinear form, no difference quotient |
    /// | `F^A_L = F^A^x K + Cᵀ G^x[dD_a] C` | `dD_a = C̃_a γ C_aᵀ + C_a γ C̃_aᵀ`, the same at `P γ Pᵀ`, `R = ½ [P₊ γ  −P₋ γ]`, `P± = C_act ± C̃_act` |
    /// | `A_L = Σ_uvw [(pũ\|vw)^x + (pu\|ṽw)^x + (pu\|vw̃)^x] Γ_tuvw` | `B̃^xᵀ Y + B̃ᵀ Y^x + B^xᵀ Ỹ + Bᵀ Ỹ^x`, B̃ and B̃^x the transform and the derivative transform over `(C, C̃_act)`, `Ỹ = (B̃_aa + B̃_aaᵀ) Γ` with each active pair transposed (Γ is symmetric in a pair only with the other's): a second walk |
    /// | the result | `assemble(F^I_L, F^A_L, A_L) + F^[x] Kᵀ` on the host, every column filled |
    ///
    /// The manager is the SCF's, made at a least holding [`least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream and the host. Its scopes,
    /// under the caller's, are its pieces in order: `to MO`, `b`, `jk
    /// derivative` (the derivative transform over `(C, C_act)` on the
    /// active density's walk), `rotated jk derivative` and `b derivative`
    /// (stages over gpu0's stream, each holding its manager calls' rows),
    /// `reads`, then the host's `assembly`.
    ///
    /// # Errors
    /// The manager calls' (`Unsupported` for a basis past the derivative
    /// kernels, before anything is launched), an enqueue's and a read's
    /// failure.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If a host end is not home: an earlier read failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m)
            && le!(self.shape.m, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.len(), self.shape.atoms)
            && le!(atoms.end, bases.0.natoms() as usize),
        "the run is at least one of the molecule's atoms and at most the spans'"
    )]
    #[debug_requires(
        eq!(h_x.len(), 3 * atoms.len() * dims.n_ao * dims.n_ao),
        "h^x is 3 s AO blocks"
    )]
    #[debug_requires(
        eq!(point.c.len(), dims.n_ao * self.shape.m)
            && eq!(kappa.len(), self.shape.m * self.shape.m)
            && eq!(fock_rotated.len(), 3 * atoms.len() * self.shape.m * self.shape.m),
        "C is n_ao × n_mo, K n_mo² and the stack the run's coordinates of n_mo²"
    )]
    #[debug_requires(
        fits_i32!((self.shape.q * self.shape.a).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m)),
        "n_aux n_act n_mo and 3 s n_mo² are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the run, its integrals, the point and the rotation"
    )]
    #[expect(clippy::too_many_lines, reason = "the rotation, piece by piece")]
    #[track_caller]
    pub fn fock_rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        atoms: Range<usize>,
        h_x: &[f64],
        m1: Part<'_, f64>,
        point: &Point<'_>,
        kappa: Part<'_, f64>,
        fock_rotated: &mut [f64],
    ) -> Status {
        let sh = self.shape;
        let (n, m, nc, a, q) = (sh.n, sh.m, sh.nc, sh.a, sh.q);
        let (m2, a2, n2) = (m * m, a * a, n * n);
        let w = 3 * atoms.len();
        let (ni, mi, ai, qi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(q)?);
        let (a2i, qai, wmi) = (as_i32(a2)?, as_i32(q * a)?, as_i32(w * m2)?);
        let c = point.c;
        let c_act = part(&c, n * nc, n * a);
        let (gamma, gamma2) = point.rdms;
        let first = atoms.start;
        let Tenants {
            records,
            ao: ao_dev,
            stacks,
            ax,
            slab,
            b,
            y,
            yx,
            right,
            half,
            square,
            h_up,
            h_b,
            h_down,
            h_zero,
            h_work,
            rotation,
            ..
        } = self;
        let Rotation {
            c_rot,
            factor,
            stacks: [fil, fal],
            act: al,
            b: bt,
            y: yt,
            pair,
            h_down: rot_down,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let [hx, _, fi, fa, gc, _] = stacks;

        // 1. h^x in the MO basis, F^I^x's start at it, ½ C_act γ and C̃ = C K.
        let stage = scope!("to MO");
        {
            let gpu = held.gpu(GPU0);
            let mut up = crate::home(h_up, "uploads'");
            up[..w * n2].copy_from_slice(h_x);
            let mut to = part_mut(ao_dev, 0, w * n2);
            *h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
            for x in 0..w {
                fb_recipes::congruence(
                    gpu,
                    (m, n, n, m),
                    (OP_T, &c),
                    &part(ao_dev, x * n2, n2),
                    (OP_N, &c),
                    (1.0, 0.0),
                    half,
                    &mut part_mut(hx, x * m2, m2),
                )?;
            }
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(hx, 0, w * m2),
                wmi,
                0.0,
                &part(hx, 0, w * m2),
                wmi,
                &mut part_mut(fi, 0, w * m2),
                wmi,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, ai, ai, 0.5, &c_act, ni, &gamma, ai, 0.0, right, ni,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &kappa, mi, 0.0, c_rot, ni,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 2. B over (C, C_act) and B̃ over (C, C̃_act), Y = B_aa Γ and
        //    Ỹ = (B̃_aa + its pair's transpose) Γ: Γ is symmetric in a pair
        //    only together with the other pair, so both of (vw)'s indices
        //    rotate apart.
        let stage = scope!("b");
        let c_act_rot = part(c_rot, n * nc, n * a);
        for (rotated, right_factor, into, products) in
            [(false, c_act, &mut *b, &mut *y), (true, c_act_rot, bt, yt)]
        {
            let mut host = crate::home(h_b, "transform's");
            manager.transform(
                dims,
                bases.0,
                held,
                (c, m),
                (right_factor, a),
                (None, &mut host),
            )?;
            let gpu = held.gpu(GPU0);
            let mut to = part_mut(into, 0, q * m * a);
            *h_b = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
            let aa = part(into, q * a * nc, q * a2);
            let aa = if rotated {
                pair_symmetrized(gpu, q, a, &aa, pair)?;
                part(pair, 0, q * a2)
            } else {
                aa
            };
            gpu.gemm(
                OP_N, OP_N, qi, a2i, a2i, 1.0, &aa, qi, &gamma2, a2i, 0.0, products, qi,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 3. F^I^x and F^A^x, as a run's, then each times K; on the active
        //    density's walk the fitted derivative over (C, C_act): A^x =
        //    B^xᵀ Y + Bᵀ Y^x, and A_L's `B^xᵀ Ỹ + B̃ᵀ Y^x`.
        let stage = scope!("jk derivative");
        if nc > 0 {
            manager.jk_derivative(
                dims,
                bases,
                held,
                records,
                atoms.clone(),
                (part(&c, 0, n * nc), None, nc),
                m1,
                atoms.len(),
                fock_carry(
                    Carry {
                        c,
                        n,
                        m,
                        first,
                        square: &mut *square,
                        half: &mut *half,
                    },
                    fi,
                    1.0,
                ),
            )?;
        }
        let block = q * m * a;
        manager.jk_derivative_and_transform(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            ((c_act, Some(part(right, 0, n * a)), a), m1, atoms.len()),
            fock_carry(
                Carry {
                    c,
                    n,
                    m,
                    first,
                    square: &mut *square,
                    half: &mut *half,
                },
                fa,
                0.0,
            ),
            ((c, m), (c_act, a)),
            part(&*b, 0, block),
            &mut part_mut(slab, 0, w * block),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let mut ax_x = part_mut(&mut *ax, x * m * a, m * a);
                    let mut al_x = part_mut(&mut *al, x * m * a, m * a);
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &bx_aa, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 0.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*yt, qai, 0.0, &mut al_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*bt, qai, &*yx, qai, 1.0, &mut al_x, mi,
                    )?;
                }
                Ok(())
            },
        )?;
        {
            let gpu = held.gpu(GPU0);
            let stride = as_i64(m * m)?;
            for (from, into) in [(&*fi, &mut *fil), (&*fa, &mut *fal)] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    from,
                    mi,
                    stride,
                    &kappa,
                    mi,
                    0,
                    0.0,
                    into,
                    mi,
                    stride,
                    as_i32(w)?,
                )?;
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 4. G^x of the rotated densities onto them, each the symmetric
        //    part of a non-symmetric pair `(X, X̃)`, X̃ = C̃'s columns of X,
        //    as one two-factor walk at 2 k columns: `L = [P₊ P₋]` and
        //    `R = [r₊ −r₋]`, `P± = X ± X̃`, `r± = P±` for the core's
        //    `2 P Pᵀ` and `½ P± γ` for the active density's `P γ Pᵀ`, so
        //    `2 L Rᵀ = D(P₊) − D(P₋)` is exactly twice the rotated density
        //    and half its G^x is G^x of it, an identity of the bilinear
        //    form and no difference quotient. The columns go in chunks of
        //    at most n_ao, the manager's widest factor, each walk's G^x
        //    added to the last's: one walk unless `2 k > n_ao`.
        let stage = scope!("rotated jk derivative");
        for (columns, k, into) in [(0, nc, &mut *fil), (nc, a, &mut *fal)] {
            if k == 0 {
                continue;
            }
            let (x, x_rot) = (
                part(&c, n * columns, n * k),
                part(c_rot, n * columns, n * k),
            );
            let (nk, ki, active) = (n * k, as_i32(k)?, columns == nc);
            let (mut lefts, mut rights) = split_at_mut(&mut *factor, 2 * nk);
            {
                let gpu = held.gpu(GPU0);
                for (sign, side) in [(1.0, 0), (-1.0, 1)] {
                    let mut p = part_mut(&mut lefts, side * nk, nk);
                    gpu.geam(
                        OP_N, OP_N, ni, ki, 1.0, &x, ni, sign, &x_rot, ni, &mut p, ni,
                    )?;
                    let mut r = part_mut(&mut rights, side * nk, nk);
                    if active {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ai,
                            ai,
                            0.5 * sign,
                            &part(&lefts, side * nk, nk),
                            ni,
                            &gamma,
                            ai,
                            0.0,
                            &mut r,
                            ni,
                        )?;
                    } else {
                        gpu.geam(
                            OP_N, OP_N, ni, ki, sign, &x, ni, 1.0, &x_rot, ni, &mut r, ni,
                        )?;
                    }
                }
            }
            for (i, start) in (0..2 * k).step_by(n).enumerate() {
                let cols = start..(start + n).min(2 * k);
                let beta = if i == 0 { 0.0 } else { 1.0 };
                manager.jk_derivative(
                    dims,
                    bases,
                    held,
                    records,
                    atoms.clone(),
                    (
                        part(&lefts, n * cols.start, n * cols.len()),
                        Some(part(&rights, n * cols.start, n * cols.len())),
                        cols.len(),
                    ),
                    m1,
                    atoms.len(),
                    fock_carry(
                        Carry {
                            c,
                            n,
                            m,
                            first,
                            square: &mut *square,
                            half: &mut *half,
                        },
                        gc,
                        beta,
                    ),
                )?;
            }
            let gpu = held.gpu(GPU0);
            let whole = w * m2;
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(into, 0, whole),
                wmi,
                0.5,
                &part(gc, 0, whole),
                wmi,
                &mut part_mut(hx, 0, whole),
                wmi,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(into, 0, whole), &part(hx, 0, whole))?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 5. The walk over (C, C̃_act): A_L's `B̃^xᵀ Y + Bᵀ Ỹ^x`.
        let stage = scope!("b derivative");
        manager.transform_derivative(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            (c, m),
            (c_act_rot, a),
            m1,
            (&mut part_mut(slab, 0, w * block), atoms.len()),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let mut al_x = part_mut(&mut *al, x * m * a, m * a);
                    pair_symmetrized(gpu, q, a, &bx_aa, &mut *pair)?;
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &*pair, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 1.0, &mut al_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut al_x, mi,
                    )?;
                }
                Ok(())
            },
        )?;

        stage.end([held.gpu(GPU0).stream()])?;

        // 6. Read back, then on the host F^[x] and
        //    `assemble(F^I_L, F^A_L, A_L) + F^[x] Kᵀ`.
        let stage = scope!("reads");
        let gpu = held.gpu(GPU0);
        let [_, _, e_fi, e_fa, _, _, e_ax, _] = h_down;
        let [e_fil, e_fal, e_al, e_k] = rot_down;
        for (end, from, len) in [
            (&mut *e_fi, &*fi, w * m2),
            (&mut *e_fa, &*fa, w * m2),
            (&mut *e_ax, &*ax, w * m * a),
            (&mut *e_fil, &*fil, w * m2),
            (&mut *e_fal, &*fal, w * m2),
            (&mut *e_al, &*al, w * m * a),
        ] {
            read(gpu, end, from, len)?;
        }
        let [e_gamma, _, _] = h_zero;
        read(gpu, e_k, &kappa, m2)?;
        read(gpu, e_gamma, &gamma, a2)?;
        drop(stage);
        let _assembly = scope!("assembly");
        let (d_fi, d_fa, d_ax) = (host(e_fi), host(e_fa), host(e_ax));
        let (d_fil, d_fal, d_al) = (host(e_fil), host(e_fal), host(e_al));
        let (k, g1) = (host(e_k), host(e_gamma));
        let (g1, f_x) = (&g1[..a2], &mut h_work[..m2]);
        let orbitals = Orbitals { m, nc, a };
        for x in 0..w {
            let (sq, ma) = (x * m2..(x + 1) * m2, x * m * a..(x + 1) * m * a);
            let from = Focks {
                fi: &d_fi[sq.clone()],
                fa: &d_fa[sq.clone()],
                act: &d_ax[ma.clone()],
            };
            assemble(orbitals, g1, from, f_x);
            let out = &mut fock_rotated[sq.clone()];
            let from = Focks {
                fi: &d_fil[sq.clone()],
                fa: &d_fal[sq],
                act: &d_al[ma],
            };
            assemble(orbitals, g1, from, out);
            for qq in 0..m {
                for p in 0..m {
                    out[p + m * qq] += (0..m).map(|r| f_x[p + m * r] * k[qq + m * r]).sum::<f64>();
                }
            }
        }
        Ok(())
    }
}
