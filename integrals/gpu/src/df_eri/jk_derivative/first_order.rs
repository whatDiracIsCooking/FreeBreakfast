//! Forms the derivative J/K at first-order left factors,
//! [`EriManager::jk_derivative_first_order`].

use std::ops::Range;
use std::sync::PoisonError;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, PinnedBuf, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_recipes::Parity;

use super::blocks::{
    BlockSizes, CELL_FIELDS, Sizing, WalkBlock, atom_blocks, block_sizes, bra_work,
    derivative_block, kept_on, kept_pairs, walk_blocks, walk_records,
};
use super::contract::{BlockRows, BlockScratch, Coulomb, Factor, RunAtoms, Terms, contract_block};
use super::fit::{BlockFactors, Fitted, Pass, fit_block};
use super::plan::{DerivativeLayout, Widths, derivative_layout, run_fits};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::gradient::{Bases, GpuRecords, ResidentScratch};
use crate::df_eri::manager::GpuState;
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
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.basis.natoms() as usize),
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
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (Part<'_, f64>, Part<'_, f64>, usize),
        most: usize,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let Bases { basis, aux } = bases;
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
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, as the derivative J/K forms them.
        let recs = walk_records(
            "jk_derivative_first_order",
            d,
            basis,
            aux,
            self.threshold,
            gpus[GPU0],
            scratch,
        )?;
        let kept = kept_pairs(d, basis, &recs.bra);
        let bra_recs = bra_work(&kept);

        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Kept(&kept, &bra_recs)));
        let most = Most {
            lefts: m,
            atoms: most.min(atoms.len()),
            rows: self.jk_width.max(1),
        };
        let (buf, pinned) = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let w = widest(d, k, &most, sizes, buf, pinned)?;
        let l = derivative_layout(d, w, sizes);
        let mut rooms = Rooms::carve(&mut state[GPU0].buf, &l, d, w, sizes);
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);
        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let call = FirstOrder {
            pass: Pass {
                l: &l,
                d,
                basis,
                b: &host,
                rows: w.rows,
                shares: &shares,
                l_fac: &self.l[GPU0],
                per_run: w.atoms,
            },
            aux,
            lefts,
            right,
            recs,
            kept: &kept,
            bra_recs: &bra_recs,
            sizes,
            blocks: &blocks,
            orbital: &orbital,
            m,
            mb: w.lefts.unwrap_or(1),
            k,
            n,
            q,
            n2,
            nk,
            ni,
            ki,
        };
        call.fit(&mut gpus, &mut state, &mut rooms)?;
        let gpu: &GpuResources = &*gpus[GPU0];
        call.fold_right(gpu, &mut rooms)?;
        let st = &mut state[GPU0];
        let mut first = atoms.start;
        while first < atoms.end {
            let run = first..(first + w.atoms).min(atoms.end);
            first = run.end;
            call.run(gpu, st, run, &mut rooms, &mut carry)?;
        }
        drop(host);
        Ok(())
    }
}

/// The most a first-order call's widths may be: its left factors, the
/// atoms a run, and the rows of B a batch.
struct Most {
    lefts: usize,
    atoms: usize,
    rows: usize,
}

/// The call's widths at R's `k` columns: the widest block of left factors
/// at a run of one atom, the widest run beside it, then the widest batch
/// beside both, each at most `most`'s, in an ERI buffer of `buf` bytes and
/// a pinned staging of `pinned`; `Unsupported` when no run of one atom at
/// one left factor fits.
fn widest(
    d: &EriDims,
    k: usize,
    most: &Most,
    sizes: BlockSizes,
    buf: usize,
    pinned: usize,
) -> Result<Widths> {
    let at = |rows: usize, s: usize, mb: usize| Widths {
        rows,
        atoms: s,
        cols: k,
        dens: 1,
        lefts: Some(mb),
    };
    let fits = |w: Widths| run_fits(d, w, sizes, buf, pinned);
    if !fits(at(1, 1, 1)) {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no first-order derivative J/K run of one atom at one left \
             factor fits the ERI buffer; raise it, and make the manager with \
             EriManager::jk_derivative_least at R's columns (EriManager::jk_derivative_fits \
             asks the same of a plan)",
        ));
    }
    let mb = widest_in(1, most.lefts, |mb| fits(at(1, 1, mb))).unwrap_or(1);
    let per_run = widest_in(1, most.atoms, |s| fits(at(1, s, mb))).unwrap_or(1);
    let rows = widest_in(1, most.rows, |r| fits(at(r, per_run, mb))).unwrap_or(1);
    Ok(at(rows, per_run, mb))
}

/// gpu0's tenants of the call's regions, the layout's of the same names:
/// `v` is K's output region, a block of left factors' `K R`, then V.
struct Rooms {
    dm: DeviceTenant<f64>,
    dv: DeviceTenant<f64>,
    cf: DeviceTenant<f64>,
    jh: DeviceTenant<f64>,
    v: DeviceTenant<f64>,
    jp: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    scratch: BlockScratch,
    cells_dev: DeviceTenant<i32>,
}

impl Rooms {
    /// The tenants of `l`'s regions in `buf`, gpu0's ERI buffer, at the
    /// widths `w` and the block sizes `sizes` the layout was made at.
    fn carve(
        buf: &mut DeviceBuf<u8>,
        l: &DerivativeLayout,
        d: &EriDims,
        w: Widths,
        sizes: BlockSizes,
    ) -> Self {
        let (n, q, nb) = (d.n_ao, d.n_aux, sizes.nb);
        let (n2, nk) = (n * n, n * w.cols);
        let stack = 3 * w.atoms * n2;
        let mb = w.lefts.unwrap_or(1);
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let dm = tenant(l.dm[0], n2);
        let dv = tenant(l.dv[0], q);
        let cf = tenant(l.cf[0], q * nk);
        let jh = tenant(l.jh, stack);
        let v = tenant(l.ko, mb * 3 * w.atoms * nk);
        let jp = tenant(l.jp, stack);
        let x = tenant(l.x, 3 * n2 * nb);
        let scratch = BlockScratch {
            e: tenant(l.e, n2 * nb),
            zb: tenant(l.zb, nb * nk),
            zv: tenant(l.zv, nb * nk),
            za: tenant(l.za, nb * nk),
            cfb: tenant(l.cfb, nb * nk),
            fm: tenant(l.fm, nb * nk),
        };
        let cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.cells));
        Self {
            dm,
            dv,
            cf,
            jh,
            v,
            jp,
            x,
            scratch,
            cells_dev,
        }
    }
}

/// One run of atoms: its atoms and their count, a left factor's `K R`
/// (then its V) over the run's coordinates, the run's orbital rows, the
/// kept pairs with a shell on them, and its walk over the aux atoms'
/// blocks.
struct Run {
    run: Range<usize>,
    s: usize,
    slab: usize,
    rows: Range<usize>,
    run_kept: Vec<Vec<[i32; 4]>>,
    walk: Vec<WalkBlock>,
}

/// One block of left factors in one run: its first and its count.
struct Lefts<'a> {
    at: &'a Run,
    y0: usize,
    yb: usize,
}

/// What every stage of one first-order call reads: the pass over B's rows
/// with the layout, the factors, the records and the kept pairs, the
/// atoms' blocks, and the extents.
struct FirstOrder<'a> {
    pass: Pass<'a>,
    aux: &'a BasisSet,
    /// The left factors side by side, `n_ao × k m`.
    lefts: Part<'a, f64>,
    /// R, `n_ao × k`.
    right: Part<'a, f64>,
    recs: &'a GpuRecords<'a>,
    kept: &'a [Vec<[i32; 4]>],
    bra_recs: &'a [usize],
    sizes: BlockSizes,
    /// Each atom's aux shells and functions.
    blocks: &'a [(Range<usize>, Range<usize>)],
    /// Each atom's orbital functions.
    orbital: &'a [Range<usize>],
    /// The left factors.
    m: usize,
    /// The left factors a block.
    mb: usize,
    k: usize,
    n: usize,
    q: usize,
    n2: usize,
    nk: usize,
    ni: i32,
    ki: i32,
}

impl FirstOrder<'_> {
    /// The fit: `D = 2 R Rᵀ` on gpu0, to the others through the host; d
    /// and R's fitted pairs over every GPU's share of B's rows.
    fn fit(
        &self,
        gpus: &mut [&mut GpuResources],
        state: &mut [GpuState],
        rooms: &mut Rooms,
    ) -> Status {
        let (n2, ni, ki, l) = (self.n2, self.ni, self.ki, self.pass.l);
        let right = &self.right;
        gpus[GPU0].gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            ki,
            2.0,
            right,
            ni,
            right,
            ni,
            0.0,
            &mut rooms.dm,
            ni,
        )?;
        if gpus.len() > 1 {
            state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
            let to_dm = l.r.span(l.dm[0], n2);
            broadcast(state, &part(&rooms.dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
        }
        fit_block(
            gpus,
            state,
            &self.pass,
            &BlockFactors {
                left: self.right,
                right: None,
                kb: self.k,
            },
            Fitted {
                dm: &mut rooms.dm,
                dv: &mut rooms.dv,
                cf: &mut rooms.cf,
                i: 0,
                gamma: true,
            },
        )
    }

    /// R folded into the fitted pairs, `c_R R`: `n_aux × k k` at
    /// `P + n_aux (i + k j)`, c's first `n_aux k²` elements, as c over
    /// `(P, i)` rows is `n_aux k × n_ao` and its product with R the first k
    /// columns at the same leading dimension.
    ///
    /// A block of rows at a time through E's room, each block's product
    /// written over its own rows once it is formed: no later block reads
    /// them.
    fn fold_right(&self, gpu: &GpuResources, rooms: &mut Rooms) -> Status {
        let (n, q, k, nk) = (self.n, self.q, self.k, self.nk);
        let (ni, ki) = (self.ni, self.ki);
        let qk = q * k;
        let qki = blas_extent("qk", qk)?;
        for r0 in (0..qk).step_by(n * self.sizes.nb) {
            let r = (n * self.sizes.nb).min(qk - r0);
            let ri = blas_extent("r", r)?;
            gpu.gemm(
                OP_N,
                OP_N,
                ri,
                ki,
                ni,
                1.0,
                &part(&rooms.cf, r0, q * nk - r0),
                qki,
                &self.right,
                ni,
                0.0,
                &mut rooms.scratch.e,
                ri,
            )?;
            gpu.stream().copy_2d(
                &mut part_mut(&mut rooms.cf, r0, q * nk - r0),
                qki,
                &rooms.scratch.e,
                ri,
                ri,
                ki,
            )?;
        }
        Ok(())
    }

    /// One run of atoms, a block of left factors at a time: each block's
    /// `K R` over the aux atoms' blocks, the run's `T^x d` in the first,
    /// then V and the carry.
    fn run(
        &self,
        gpu: &GpuResources,
        st: &mut GpuState,
        run: Range<usize>,
        rooms: &mut Rooms,
        carry: &mut impl FnMut(&GpuResources, Range<usize>, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let (n, nk) = (self.n, self.nk);
        let (ring, pinned) = (&st.ring[0], &mut st.pinned);
        let s = run.len();
        let rows = self.orbital[run.start].start..self.orbital[run.end - 1].end;
        let run_kept = kept_on(self.kept, &rows);
        let outside = BlockSizes {
            nb: self.sizes.nb * n / rows.len().max(1),
            ..self.sizes
        };
        let walk = walk_blocks(
            self.aux,
            self.blocks,
            &run,
            &run_kept,
            self.bra_recs,
            outside,
        );
        // A left factor's K R, then its V: a run's coordinates' n_ao × k.
        let at = Run {
            s,
            slab: 3 * s * nk,
            rows,
            run_kept,
            walk,
            run,
        };
        gpu.stream().zero(&mut rooms.jh)?;
        for cut in chunk_ranges(0..self.m, self.mb) {
            let lefts = Lefts {
                at: &at,
                y0: cut.start,
                yb: cut.len(),
            };
            let (y0, yb) = (lefts.y0, lefts.yb);
            gpu.stream()
                .zero(&mut part_mut(&mut rooms.v, 0, yb * at.slab))?;
            self.exchange_terms(gpu, ring, pinned, &lefts, rooms)?;
            // T^x d = jh + jhᵀ, once a run, into J's room.
            if y0 == 0 {
                self.coulomb(gpu, &at, rooms)?;
            }
            self.v_terms(gpu, &lefts, rooms)?;
            carry(
                gpu,
                at.run.clone(),
                y0..y0 + yb,
                part(&rooms.v, 0, 3 * s * yb * nk),
            )?;
        }
        Ok(())
    }

    /// A block of left factors' `K_y R` over every aux block of the run's
    /// walk, each block's X built once and contracted with every left
    /// factor of the block; `T^x d`'s half with the first left factor of
    /// the run.
    fn exchange_terms(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        pinned: &mut PinnedBuf<u8>,
        lefts: &Lefts<'_>,
        rooms: &mut Rooms,
    ) -> Status {
        let (n, q, k, nk) = (self.n, self.q, self.k, self.nk);
        let (l, recs, at) = (self.pass.l, self.recs, lefts.at);
        let stack = 3 * self.pass.per_run * self.n2;
        let run = RunAtoms {
            d: self.pass.d,
            orbital: self.orbital,
            run: &at.run,
            nb_max: self.sizes.nb,
        };
        for WalkBlock { own, shells, funcs } in &at.walk {
            let whole = own.is_some();
            let (bk, br, r0, n_row) = if whole {
                (self.kept, 0..n, 0, n)
            } else {
                (
                    &at.run_kept[..],
                    at.rows.clone(),
                    at.rows.start,
                    at.rows.len(),
                )
            };
            derivative_block(
                gpu,
                ring,
                (self.pass.d, self.aux, bk, self.bra_recs),
                (&recs.bra, &recs.aux_dev, &recs.aux_rec, &recs.aux_sph),
                (shells, funcs, br, !whole),
                (pinned, &l.p, l.h_cells),
                &mut rooms.cells_dev,
                &mut rooms.x,
            )?;
            let rows = BlockRows {
                own: *own,
                funcs,
                r0,
                n_row,
            };
            for y in 0..lefts.yb {
                // T^x d with the first left factor of the run.
                let coulomb = lefts.y0 == 0 && y == 0;
                contract_block(
                    gpu,
                    &run,
                    &rows,
                    &Factor {
                        x: &rooms.x,
                        cf: &rooms.cf,
                        c: part(&self.lefts, nk * (lefts.y0 + y), nk),
                        o: k,
                        nr: k,
                    },
                    &mut rooms.scratch,
                    &mut Terms {
                        kh: part_mut(&mut rooms.v, y * at.slab, at.slab),
                        coulomb: coulomb.then(|| Coulomb {
                            dv: part(&rooms.dv, 0, q),
                            jh: part_mut(&mut rooms.jh, 0, stack),
                        }),
                        fit: None,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// `T^x d = jh + jhᵀ` for each of the run's coordinates, into J's
    /// room.
    fn coulomb(&self, gpu: &GpuResources, at: &Run, rooms: &mut Rooms) -> Status {
        let (n, n2) = (self.n, self.n2);
        for xl in 0..3 * at.s {
            let jx = part(&rooms.jh, xl * n2, n2);
            fb_recipes::symmetrize(
                gpu,
                n,
                (1.0, Parity::Symmetric),
                &jx,
                &mut part_mut(&mut rooms.jp, xl * n2, n2),
            )?;
        }
        Ok(())
    }

    /// `V_y = (T^x d) L_y − K_y R` for each left factor of the block and
    /// each of the run's coordinates, over `K_y R` where it lies.
    fn v_terms(&self, gpu: &GpuResources, lefts: &Lefts<'_>, rooms: &mut Rooms) -> Status {
        let (n2, nk, ni, ki) = (self.n2, self.nk, self.ni, self.ki);
        let s = lefts.at.s;
        for y in 0..lefts.yb {
            let ly = part(&self.lefts, nk * (lefts.y0 + y), nk);
            for xl in 0..3 * s {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ki,
                    ni,
                    1.0,
                    &part(&rooms.jp, xl * n2, n2),
                    ni,
                    &ly,
                    ni,
                    -1.0,
                    &mut part_mut(&mut rooms.v, nk * (xl + 3 * s * y), nk),
                    ni,
                )?;
            }
        }
        Ok(())
    }
}
