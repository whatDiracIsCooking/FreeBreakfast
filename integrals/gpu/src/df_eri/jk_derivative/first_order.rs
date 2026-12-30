//! Forms the derivative J/K at first-order left factors,
//! [`EriManager::jk_derivative_first_order`].

use std::ops::Range;
use std::sync::PoisonError;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{LockId, ManagerId, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_recipes::Parity;

use super::blocks::{
    BlockSizes, CELL_FIELDS, Sizing, WalkBlock, atom_blocks, block_sizes, bra_work,
    derivative_block, kept_on, kept_pairs, walk_blocks,
};
use super::contract::{BlockRows, BlockScratch, Coulomb, Factor, RunAtoms, Terms, contract_block};
use super::fit::{BlockFactors, Fitted, Pass, fit_block};
use super::plan::{Widths, derivative_layout, run_fits};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::gradient::{Carved, GpuRecords, ResidentScratch, records};
use crate::df_eri::layout::scratch_layout_past;
use crate::df_eri::{EriDims, EriManager, GPU0};

impl EriManager {
    /// The derivative integrals' half-transforms at several first-order
    /// left factors against one right factor, with the fit held fixed: for
    /// each nuclear coordinate `x = 3 A + k` of the atoms `atoms` and each
    /// left factor `L_y` (`n_ao × k`),
    ///
    /// ```text
    /// V^x_y = Σ_P T^x_P L_y (d_P I − c_P)
    /// d = M⁻¹ u(2 R Rᵀ),   (c_P)_ji = Σ_Q M⁻¹_PQ (R_j R_i|Q)
    /// ```
    ///
    /// an `n_ao × k` matrix, `T^x_P = ∂(mn|P)/∂x` over all three centres
    /// and `T`, `M = (P|Q)`, `u` as for [`Self::jk_derivative`]. It is that
    /// call's `T^x d` and K's `T^x_Lj c_Rjᵀ` at `L = L_y` contracted with
    /// R, with none of the fit's response (no `M¹`, no `u^x`): the cubic's
    /// fit is stationary, so its E1 terms are these at the left factors
    /// `C U^y_o` and `R = C_o`, `4 ⟨L_x, V^z_y⟩` the two of `⟨D_2^xy,
    /// J_d^(z)⟩` and `(C U^x_o | T^z | C U^y_o) · c` for every other left
    /// factor `L_x` (`docs/cubic.md`, "The passes", item 4). `factors` is
    /// `(lefts, R, k)` on gpu0, column-major: the left factors side by side,
    /// `n_ao × k m` for m of them, and R `n_ao × k`. `scratch`, `held`,
    /// `dims` and `bases` are as for [`Self::jk_derivative`], whose records
    /// either call's scratch holds.
    ///
    /// **Runs and blocks.** The atoms are taken in runs, as
    /// [`Self::jk_derivative`] takes them, and each run's left factors in
    /// blocks of `b`; `carry` is handed on gpu0 a run's atoms, a block's
    /// left factors (indices into the m) and their V, `3 s b` matrices of
    /// `n_ao × k`, coordinate `xl = 3 (A − first) + k` and left factor `y −
    /// block start` at `n_ao k (xl + 3 s y)`, which it carries out before it
    /// returns, for the next block writes them again. The widths are the
    /// widest block of left factors the ERI buffer holds at a run of one
    /// atom, at most m, then the widest run beside it, at most `most`, then
    /// the widest aux batch beside both, as [`Self::jk_derivative`] chooses
    /// its block of columns. A run of one atom at one left factor holds
    /// within [`Self::jk_derivative`]'s at one block of R's k columns, its
    /// K terms `n_ao × k` where that call's are `n_ao²`: a plan asks
    /// [`Self::jk_derivative_least`] and [`Self::jk_derivative_fits`] at
    /// `cols = k`.
    ///
    /// **The steps.** The fit once a call, every GPU over its share of B's
    /// rows, summed onto gpu0 (that call's step 1 at R alone): `d` and R's
    /// fitted pairs `c_R`, then R folded into them, `c_R R` (`n_aux k²`),
    /// over c's own room. Then each run, a block of left factors at a
    /// time, walks every aux atom B on gpu0: `ssxeri3`'s block X once a
    /// block of left factors, and from it each left factor's K terms as
    /// that call forms them at `L = L_y` (its `Z`, `[m on A]` and `[l on
    /// A]` terms) but against `c_R R` in place of `c_R`, so `K_y R`
    /// whole and never `K_y`, and the run's `T^x d` in its first block;
    /// then `V_y = (T^x d) L_y − K_y R` by one gemm a coordinate and left
    /// factor. A block of left factors repeats the walk's `ssxeri3`
    /// launches and X's transposes; the K terms' flops are each left
    /// factor's own, about `24 n_ao² k n_aux + 12 n_ao k² n_aux` a left
    /// factor over a molecule's coordinates, where `K_y` whole, as that
    /// call forms it, is about `18 n_ao³ n_aux + 18 n_ao² k n_aux`. No sum
    /// depends on the number of GPUs but the fit's over B's rows.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when
    /// no run of one atom at one left factor fits the ERI buffer: raise
    /// `[eri] mem_per_gpu`. Whatever `carry` returns. `Unsupported`,
    /// before anything is launched, for an orbital shell past g or an aux
    /// shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.1.len(), dims.n_ao * factors.2)
            && le!(dims.n_ao * factors.2, factors.0.len())
            && eq!(factors.0.len() % (dims.n_ao * factors.2), 0),
        "R is n_ao × k, k at least 1 and at most n_ao, and the left factors one or more n_ao × k"
    )]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[track_caller]
    pub fn jk_derivative_first_order(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (Part<'_, f64>, Part<'_, f64>, usize),
        most: usize,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let (lefts, right, k) = factors;
        let (n, q) = (d.n_ao, d.n_aux);
        let (n2, nk) = (n * n, n * k);
        let m = lefts.len() / nk;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, as the derivative J/K forms them.
        let (lease, past, carved) = scratch.parts("jk_derivative_first_order", |c| {
            matches!(c, Carved::Transform(_))
        });
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
            *carved = Carved::Transform(Box::new(GpuRecords {
                bra,
                aux_dev,
                aux_rec,
                aux_sph,
            }));
        }
        let Carved::Transform(recs) = carved else {
            unreachable!("the scratch holds the records")
        };
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        // The widths: the widest block of left factors at a run of one
        // atom, the widest run beside it, then the widest batch beside both.
        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Kept(&kept, &bra_recs)));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let at = |rows: usize, s: usize, mb: usize| Widths {
            rows,
            atoms: s,
            cols: k,
            dens: 1,
            lefts: Some(mb),
        };
        let fits =
            |rows: usize, s: usize, mb: usize| run_fits(d, at(rows, s, mb), sizes, room.0, room.1);
        if !fits(1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no first-order derivative J/K run of one atom at one left \
                 factor fits the ERI buffer; raise it, and make the manager with \
                 EriManager::jk_derivative_least at R's columns (EriManager::jk_derivative_fits \
                 asks the same of a plan)",
            ));
        }
        let mb = widest_in(1, m, |mb| fits(1, 1, mb)).unwrap_or(1);
        let per_run = widest_in(1, most.min(atoms.len()), |s| fits(1, s, mb)).unwrap_or(1);
        let rows = widest_in(1, self.jk_width.max(1), |r| fits(r, per_run, mb)).unwrap_or(1);
        let l = derivative_layout(d, at(rows, per_run, mb), sizes);
        let stack = 3 * per_run * n2;

        let buf0 = &mut state[GPU0].buf;
        let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
        let mut dm = tenant(l.dm[0], n2);
        let mut dv = tenant(l.dv[0], q);
        let mut cf = tenant(l.cf[0], q * nk);
        let mut jh = tenant(l.jh, stack);
        let mut v = tenant(l.ko, mb * 3 * per_run * nk);
        let mut jp = tenant(l.jp, stack);
        let mut x = tenant(l.x, 3 * n2 * sizes.nb);
        let mut scratch = BlockScratch {
            e: tenant(l.e, n2 * sizes.nb),
            zb: tenant(l.zb, sizes.nb * nk),
            zv: tenant(l.zv, sizes.nb * nk),
            za: tenant(l.za, sizes.nb * nk),
            cfb: tenant(l.cfb, sizes.nb * nk),
            fm: tenant(l.fm, sizes.nb * nk),
        };
        let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.cells));
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);

        // The fit: D = 2 R Rᵀ on gpu0, to the others through the host; d and
        // R's fitted pairs over every GPU's share of B's rows.
        gpus[GPU0].gemm(
            OP_N, OP_T, ni, ni, ki, 2.0, &right, ni, &right, ni, 0.0, &mut dm, ni,
        )?;
        if n_gpus > 1 {
            state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
            let to_dm = l.r.span(l.dm[0], n2);
            broadcast(&mut state, &part(&dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
        }
        fit_block(
            &mut gpus,
            &mut state,
            &Pass {
                l: &l,
                d,
                basis,
                b,
                rows,
                shares: &shares,
                l_fac: &self.l[GPU0],
                per_run,
            },
            &BlockFactors {
                left: right,
                right: None,
                kb: k,
            },
            Fitted {
                dm: &mut dm,
                dv: &mut dv,
                cf: &mut cf,
                i: 0,
                gamma: true,
            },
        )?;

        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let nb_max = sizes.nb;
        let gpu: &GpuResources = &*gpus[GPU0];
        // R folded into the fitted pairs, `c_R R`: `n_aux × k k` at
        // `P + n_aux (i + k j)`, c's first `n_aux k²` elements, as c over
        // `(P, i)` rows is `n_aux k × n_ao` and its product with R the
        // first k columns at the same leading dimension. A block of rows at
        // a time through E's room, each block's product written over its
        // own rows once it is formed: no later block reads them.
        let qk = q * k;
        let qki = blas_extent("qk", qk)?;
        for r0 in (0..qk).step_by(n * sizes.nb) {
            let r = (n * sizes.nb).min(qk - r0);
            let ri = blas_extent("r", r)?;
            gpu.gemm(
                OP_N,
                OP_N,
                ri,
                ki,
                ni,
                1.0,
                &part(&cf, r0, q * nk - r0),
                qki,
                &right,
                ni,
                0.0,
                &mut scratch.e,
                ri,
            )?;
            gpu.stream().copy_2d(
                &mut part_mut(&mut cf, r0, q * nk - r0),
                qki,
                &scratch.e,
                ri,
                ri,
                ki,
            )?;
        }
        let st = &mut state[GPU0];
        let (ring, pinned) = (&st.ring[0], &mut st.pinned);
        let mut first = atoms.start;
        while first < atoms.end {
            let run = first..(first + per_run).min(atoms.end);
            let s = run.len();
            // A left factor's K R, then its V: a run's coordinates' n_ao × k.
            let slab = 3 * s * nk;
            let rows = orbital[run.start].start..orbital[run.end - 1].end;
            let run_kept = kept_on(&kept, &rows);
            let outside = BlockSizes {
                nb: nb_max * n / rows.len().max(1),
                ..sizes
            };
            let walk = walk_blocks(aux, &blocks, &run, &run_kept, &bra_recs, outside);
            gpu.stream().zero(&mut jh)?;
            for cut in chunk_ranges(0..m, mb) {
                let (y0, yb) = (cut.start, cut.len());
                gpu.stream().zero(&mut part_mut(&mut v, 0, yb * slab))?;
                for WalkBlock { own, shells, funcs } in &walk {
                    let whole = own.is_some();
                    let (bk, br, r0, n_row) = if whole {
                        (&kept, 0..n, 0, n)
                    } else {
                        (&run_kept, rows.clone(), rows.start, rows.len())
                    };
                    derivative_block(
                        gpu,
                        ring,
                        (d, aux, bk, &bra_recs),
                        (bra, aux_dev, aux_rec, aux_sph),
                        (shells, funcs, br, !whole),
                        (pinned, &l.p, l.h_cells),
                        &mut cells_dev,
                        &mut x,
                    )?;

                    for y in 0..yb {
                        // T^x d with the first left factor of the run.
                        let coulomb = y0 == 0 && y == 0;
                        contract_block(
                            gpu,
                            &RunAtoms {
                                d,
                                orbital: &orbital,
                                run: &run,
                                nb_max,
                            },
                            &BlockRows {
                                own: *own,
                                funcs,
                                r0,
                                n_row,
                            },
                            &Factor {
                                x: &x,
                                cf: &cf,
                                c: part(&lefts, nk * (y0 + y), nk),
                                o: k,
                                nr: k,
                            },
                            &mut scratch,
                            &mut Terms {
                                kh: part_mut(&mut v, y * slab, slab),
                                coulomb: coulomb.then(|| Coulomb {
                                    dv: part(&dv, 0, q),
                                    jh: part_mut(&mut jh, 0, stack),
                                }),
                                fit: None,
                            },
                        )?;
                    }
                }
                // T^x d = jh + jhᵀ, once a run, into J's room.
                if y0 == 0 {
                    for xl in 0..3 * s {
                        let jx = part(&jh, xl * n2, n2);
                        fb_recipes::symmetrize(
                            gpu,
                            n,
                            (1.0, Parity::Symmetric),
                            &jx,
                            &mut part_mut(&mut jp, xl * n2, n2),
                        )?;
                    }
                }
                // V_y = (T^x d) L_y − K_y R, over K_y R where it lies.
                for y in 0..yb {
                    let ly = part(&lefts, nk * (y0 + y), nk);
                    for xl in 0..3 * s {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ki,
                            ni,
                            1.0,
                            &part(&jp, xl * n2, n2),
                            ni,
                            &ly,
                            ni,
                            -1.0,
                            &mut part_mut(&mut v, nk * (xl + 3 * s * y), nk),
                            ni,
                        )?;
                    }
                }
                carry(gpu, run.clone(), y0..y0 + yb, part(&v, 0, 3 * s * yb * nk))?;
            }
            first = run.end;
        }
        drop(host);
        Ok(())
    }
}
