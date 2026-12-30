//! The store against the derivative three-index integrals with one orbital
//! index open, a run of atoms at a time: [`EriManager::lambda_derivative`],
//! its least buffer and its plan's question (`docs/mp2_hessian.md`, "The
//! Hessian"). It walks the aux atoms as the derivative J/K does
//! (`jk_derivative.rs`), on gpu0, and reads no row of B.

use std::ops::Range;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, DeviceTenant, Lease, LockId, ManagerId, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Part, blas_extent, part,
    part_mut,
};
use fb_core_gpu::flow::Held;
use fb_recipes::Parity;

use super::builder::upload_aux;
use super::gradient::{CoulombPair, Store};
use super::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_on, kept_pairs,
};
use super::layout::{Regions, scratch_layout};
use super::{EriDims, EriManager, GPU0};
use crate::df_eri::gradient::Bases;
use crate::records::BraRecords;

/// The ERI buffer and its staging during the call, for a store of
/// `n_occ × k` orbitals and `pairs` Coulomb pairs, the largest aux atom
/// `nb` functions: each pair's density symmetrised, `½ (D + Dᵀ)`; one aux
/// atom's rows of the store and of the pairs' vectors, a half-carried store
/// (`nb n_ao max(n_occ, k)`), its weight G (`nb n_ao²`), its X and the
/// cells of the largest launch. Pinned: a block's cells, and the host end
/// of the aux atom's rows of the store and of the vectors.
struct LambdaDerivativeLayout {
    r: Regions,
    p: Regions,
    ds: usize,
    sb: usize,
    vb: usize,
    h: usize,
    g: usize,
    x: usize,
    cells: usize,
    h_cells: usize,
    h_s: usize,
    h_v: usize,
}

/// The layout at a store of `(n_occ, k)` orbitals and `pairs` pairs, the
/// largest aux atom `nb` functions, the largest launch `cells` cells and a
/// block's cells `h_cells` bytes.
fn layout(
    d: &EriDims,
    (n_occ, k, pairs): (usize, usize, usize),
    (nb, cells, h_cells): (usize, usize, usize),
) -> LambdaDerivativeLayout {
    let (n, n2) = (d.n_ao, d.n_ao * d.n_ao);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    LambdaDerivativeLayout {
        ds: r.add::<f64>(pairs * n2),
        sb: r.add::<f64>(nb * n_occ * k),
        vb: r.add::<f64>(nb * pairs),
        h: r.add::<f64>(nb * n * n_occ.max(k)),
        g: r.add::<f64>(nb * n2),
        x: r.add::<f64>(3 * n2 * nb),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        h_cells: p.add::<u8>(h_cells),
        h_s: p.add::<f64>(nb * n_occ * k),
        h_v: p.add::<f64>(nb * pairs),
        r,
        p,
    }
}

/// Whether every BLAS and kernel extent of the call is an i32.
fn extents_fit(d: &EriDims, (n_occ, k): (usize, usize), nb: usize) -> bool {
    let n = d.n_ao;
    [
        3 * n * n * nb,
        nb * n * n_occ.max(k),
        nb * n_occ * k,
        nb * n * n,
    ]
    .iter()
    .all(|&e| e <= i32::MAX as usize)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::lambda_derivative`] over a
    /// store of `(n_occ, k)` orbitals and `pairs` Coulomb pairs, every
    /// shell pair of `dims` kept: what a plan that calls it hands
    /// [`Self::new`] as its `least`, so the ERI buffer and its staging hold
    /// the call. It is the same for a run of any atoms (the run's slab is
    /// the caller's) and on any number of GPUs (it runs on gpu0).
    #[must_use]
    pub fn lambda_derivative_least(
        dims: &EriDims,
        aux: &BasisSet,
        store: (usize, usize),
        pairs: usize,
    ) -> (usize, usize) {
        let sizes = block_sizes(aux, &Sizing::Plan(dims));
        let l = layout(dims, (store.0, store.1, pairs), sizes);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::lambda_derivative`] over a store of `(n_occ, k)` orbitals and
    /// `pairs` Coulomb pairs takes ([`Self::lambda_derivative_least`]), or
    /// where an extent of the call passes the kernels' or the BLAS calls'
    /// 32-bit indices: the plan's question, the same on any number of GPUs,
    /// which a caller's `mem_budget` asks before any device work, and
    /// before it hands that least to [`Self::new`]. With the key unset the
    /// buffer is raised to the least ("Sizing", on [`EriManager`]), so only
    /// the extents are asked.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // Oxygen's five occupied orbitals against all fourteen, two pairs.
    /// let least = EriManager::lambda_derivative_least(&dims, &aux, (5, 14), 2).0 as u64;
    /// let fits = |limit| EriManager::lambda_derivative_fits(&dims, &aux, (5, 14), 2, limit);
    /// assert!(fits(Some(least)).is_ok());
    /// assert!(fits(Some(least - 1)).is_err());
    /// assert!(fits(None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the call takes of the ERI buffer; or naming the extent past 32 bits.
    pub fn lambda_derivative_fits(
        dims: &EriDims,
        aux: &BasisSet,
        (n_occ, k): (usize, usize),
        pairs: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::lambda_derivative_least(dims, aux, (n_occ, k), pairs).0;
        if let Some(limit) = mem_per_gpu
            && limit < least as u64
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the store of {n_occ} × {k} orbitals against the \
                 derivative integrals takes {least} bytes of the ERI buffer; raise it"
            )));
        }
        let nb = block_sizes(aux, &Sizing::Plan(dims)).0;
        if extents_fit(dims, (n_occ, k), nb) {
            Ok(())
        } else {
            Err(Error::unsupported(format!(
                "eri: the store of {n_occ} × {k} orbitals against the derivative integrals has \
                 an extent past the 32-bit indices of its kernels and BLAS calls"
            )))
        }
    }

    /// The store against the derivative three-index integrals with one
    /// orbital index open, for every nuclear coordinate `x = 3 A + k`, a
    /// run of atoms at a time (`docs/mp2_hessian.md`, "The Hessian"):
    ///
    /// ```text
    /// Z^x_mm' = Σ_P,n ∂(mn|P)/∂x · ½ (Γ_P,m'n + Γ_P,nm')
    /// Γ_P,mn  = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// Γ is [`Self::three_center`]'s three-index density, read as it reads
    /// it: `store` ([`Store`]) is S, L, R and s, S the host's
    /// `n_aux × n_occ × k`, element `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, fitted by its
    /// caller; L the left factor, `n_ao × n_occ`, and R the right one,
    /// `n_ao × k`, both on gpu0, their columns counted from their lengths;
    /// and the scale s, −1 for the closed-shell exchange. Each of `coulomb`
    /// is a fitted vector d, `n_aux` on the host, against a density D,
    /// `n_ao²` on gpu0 ([`CoulombPair`]). So `tr Z^x` is the gradient's
    /// three-center term at x, and `Cᵀ Z^x (S_AO C)`, S_AO the overlap, is the
    /// page's `Σ_Q,q (L⁻¹ T^[x])_Q,rq Λ_Q,pq` in the MO basis, the store's
    /// index a density's (`docs/mp2_hessian.md`), the U^x T^[x] term
    /// of `2 Σ Λ · rot^xy(L⁻¹ T)`. It is the derivative integrals alone:
    /// the fit's response is not in it (the page's split has it in the
    /// separable part's `β^x β^y − r^x r^y` and in Γ^(x)). At the DF-RHF
    /// store, `k = n_occ`, `R = L = C_occ`, S the fitted occupied pairs and
    /// one pair `(d, D = 2 C_occ C_occᵀ)`, it is `(J_a − ½ K_a) D`, with
    /// `J_a = T^x d` and `K_a = 2 Σ_i T^x_i c_iᵀ`, [`Self::jk_derivative`]'s
    /// terms through the derivative integrals.
    ///
    /// `scratch` is the caller's lease, whose regions on gpu0 start with
    /// [`Self::gradient_scratch`]'s bytes. It takes no lock: the GPU guards
    /// and the manager's come in `held`, as for [`Self::build_jk`]; `dims`
    /// and `bases` are the ones the manager was made and built for. It
    /// runs on gpu0 alone, whatever the GPU count, and reads no row of B.
    ///
    /// **A run at a time.** The atoms are taken in runs of `most`, the last
    /// run the rest. Each run's matrices are written into `slab`, the
    /// caller's on gpu0, `3 most` of `n_ao²`: coordinate `3 (A − first) + k`
    /// the matrix at that index, column-major, `Z_mm'` at `m + n_ao m'`;
    /// every element of a run's `3 s` matrices is written. `carry` is handed
    /// them on gpu0 with the run's atoms: whatever it keeps of them (the
    /// page's MO blocks) it carries out before it returns, for the next run
    /// writes them again. Nothing is held for every coordinate, and the ERI
    /// buffer holds the same at any `most`.
    ///
    /// # The steps
    ///
    /// 1. **The densities, once**: each pair's `½ (D + Dᵀ)` on gpu0.
    ///
    /// **Each run** walks every aux atom B on gpu0:
    ///
    /// 2. **B's weight**: B's rows of S and of the vectors up from the
    ///    host, then `G_P,mn = ½ (Γ_P,mn + Γ_P,nm)` for B's functions,
    ///    `nb n_ao²` at `P + nb (n + n_ao m)`, by a gemm and three
    ///    strided-batched gemms through a half-carried store and one gemm
    ///    for the pairs.
    /// 3. **The walk**: `ssxeri3`'s block `X = (∇_k m n|P)` for B's
    ///    functions, and from it, by `∂(mn|P)/∂A_k = −[m on A] X_mn −
    ///    [n on A] X_nm + [P on A] (X_mn + X_nm)`, each term into its
    ///    coordinate's matrix: an `X_mn` term one gemm over `(P, n)`,
    ///    `Xᵀ G`, over every row or a run atom's; an `X_nm` term a gemm a
    ///    row n, `X_nᵀ G_n` over P, every row for B's own atom in the run
    ///    and each run atom's rows. `[P on A]` reads B's whole block, built
    ///    in full when B's atom is in the run; for an aux atom outside the
    ///    run only the cells with a shell on a run atom are launched, and
    ///    only those rows of X zeroed and read (the derivative J/K's walk).
    /// 4. Then `carry`.
    ///
    /// **The cost.** The walk is the derivative J/K's: B's whole block
    /// once, in the run that holds B's atom, and each pair's cells once
    /// more for each run holding one of its shells' atoms. Each run forms
    /// every aux atom's weight again (`4 n_aux n_ao n_occ k + 2 n_aux n_ao²
    /// (n_occ + k)` flops) and uploads the store's rows (`n_aux n_occ k`
    /// doubles); each term is `2 n_ao² nb w` flops for `w` rows, so a walk
    /// costs about `8 n_aux n_ao³` flops for the whole blocks and
    /// `4 n_aux n_ao² w` a run atom of `w` functions. The `X_nm` terms are
    /// a launch a row: about `n_ao` launches an aux atom a walk.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped, as
    /// the derivative J/K's do, and the rows of X a call reads are zeroed
    /// before its launches, so a dropped pair is zero in Z as it is in B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when the call does not fit the ERI buffer and its staging:
    /// the manager was not made with [`Self::lambda_derivative_least`];
    /// [`Self::lambda_derivative_fits`] asks the same of a plan.
    /// `Unsupported`, before anything is launched, for an orbital shell
    /// past g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    /// Whatever `carry` returns.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[requires(
        le!(1, most) && le!(most, bases.basis.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            (3 * most).checked_mul(dims.n_ao * dims.n_ao)
        ),
        "the slab is 3 most matrices of n_ao × n_ao"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, coulomb.len()), "at least one Coulomb pair")]
    #[debug_requires(
        coulomb.iter().all(|(d, density)| {
            d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
        }),
        "each pair is n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.slab.len() * dims.n_ao * dims.n_ao, dims.n_aux * store.left.len() * store.right.len()),
        "the store is n_aux × n_occ × k"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::lambda_derivative_least(dims, bases.aux, store, coulomb.len())
        }).0, self.least.0) && le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::lambda_derivative_least(dims, bases.aux, store, coulomb.len())
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn lambda_derivative(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let Bases { basis, aux } = bases;
        let (n, n2) = (d.n_ao, d.n_ao * d.n_ao);
        let (n_occ, k) = (store.left.len() / n, store.right.len() / n);
        let pairs = coulomb.len();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let gpus = held.all_gpus();
        let gpu: &GpuResources = &*gpus[GPU0];
        let st = &mut state[GPU0];
        // The tenants of this call may lie where the last call's did, which
        // gpu0's stream may still read, and that stream holds the caller's
        // work on the factors and densities: the ring stream forked behind
        // it before it writes the buffer.
        st.ring[0].fork_from(gpu.stream())?;

        // The records, formed again on gpu0's stream in the caller's
        // scratch, the screen with them.
        let sl = scratch_layout(d);
        let (aux_dev, aux_rec, aux_sph, _) = upload_aux(
            d,
            aux,
            gpu.stream(),
            scratch.device(GPU0, sl.aux),
            scratch.pinned(GPU0, sl.h_aux),
        )?;
        let bra = BraRecords::form(
            basis,
            (d.n_shell, d.n_prim),
            &d.classes,
            self.threshold,
            gpu.stream(),
            scratch,
            GPU0,
            sl.records,
        )?;
        let kept = kept_pairs(d, basis, &bra);
        let bra_recs = bra_work(&kept);

        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let nb_max = sizes.0;
        let l = layout(d, (n_occ, k, pairs), sizes);
        let room = (st.buf.len(), st.pinned.len());
        if l.r.bytes() > room.0 || l.p.bytes() > room.1 || !extents_fit(d, (n_occ, k), nb_max) {
            let least = Self::lambda_derivative_least(d, aux, (n_occ, k), pairs);
            return Err(refused(n_occ, k, &least.into(), &room.into()));
        }

        let (ring, pinned, buf) = (&st.ring[0], &mut st.pinned, &mut st.buf);
        let mut card = Card {
            gpu,
            ring,
            pinned,
            l: &l,
            ds: buf.tenant(&l.r.span::<f64>(l.ds, pairs * n2)),
            sb: buf.tenant(&l.r.span::<f64>(l.sb, nb_max * n_occ * k)),
            vb: buf.tenant(&l.r.span::<f64>(l.vb, nb_max * pairs)),
            h: buf.tenant(&l.r.span::<f64>(l.h, nb_max * n * n_occ.max(k))),
            g: buf.tenant(&l.r.span::<f64>(l.g, nb_max * n2)),
            x: buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * nb_max)),
            cells: buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1)),
        };
        // The extents: `n_ao²`'s contract, and `extents_fit` the rest.
        let call = Call {
            n,
            q: d.n_aux,
            n2,
            n_occ,
            k,
            pairs,
            ni: blas_extent("n", n)?,
            pi: blas_extent("pairs", pairs)?,
            n2i: blas_extent("n2", n2)?,
            coulomb,
            store,
        };

        symmetrized(&mut card, &call)?;

        let aux_atoms = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let recs = Records {
            d,
            aux,
            kept: &kept,
            bra_recs: &bra_recs,
            bra: &bra,
            aux_dev: &aux_dev,
            aux_rec: &aux_rec,
            aux_sph: &aux_sph,
            aux_atoms: &aux_atoms,
            orbital: &orbital,
        };
        let n_atom = orbital.len();
        let mut first = 0;
        while first < n_atom {
            let run = first..(first + most).min(n_atom);
            let cols = 3 * run.len() * n2;
            gpu.stream().zero(&mut part_mut(slab, 0, cols))?;
            run_slab(&mut card, &call, &recs, &run, slab)?;
            // 4. The run carried out.
            carry(gpu, run.clone(), part(&*slab, 0, cols))?;
            first = run.end;
        }
        Ok(())
    }
}

/// Bytes of the ERI buffer and of its pinned staging.
struct Bytes {
    buf: usize,
    pinned: usize,
}

/// The pair as the manager's leasts and rooms spell it, the buffer first.
impl From<(usize, usize)> for Bytes {
    fn from(pair: (usize, usize)) -> Self {
        Self {
            buf: pair.0,
            pinned: pair.1,
        }
    }
}

/// The refusal of a store of `n_occ × k` orbitals whose `least` bytes the
/// manager's `room` does not hold.
fn refused(n_occ: usize, k: usize, least: &Bytes, room: &Bytes) -> Error {
    Error::unsupported(format!(
        "[eri] mem_per_gpu: the store of {n_occ} × {k} orbitals against the derivative \
         integrals takes {} bytes of the ERI buffer and {} of its pinned staging, and \
         they hold {} and {}; raise it, and make the manager with \
         EriManager::lambda_derivative_least (EriManager::lambda_derivative_fits asks \
         the same of a plan)",
        least.buf, least.pinned, room.buf, room.pinned
    ))
}

/// gpu0's side of a call: its streams, the pinned staging, the layout and
/// the layout's tenants of the ERI buffer.
struct Card<'a> {
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    pinned: &'a mut PinnedBuf<u8>,
    l: &'a LambdaDerivativeLayout,
    ds: DeviceTenant<f64>,
    sb: DeviceTenant<f64>,
    vb: DeviceTenant<f64>,
    h: DeviceTenant<f64>,
    g: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    cells: DeviceTenant<i32>,
}

/// A call's extents, its Coulomb pairs and its store.
///
/// `ni`, `pi` and `n2i` are `n`, `pairs` and `n2 = n²` as the BLAS takes
/// them.
struct Call<'a> {
    n: usize,
    q: usize,
    n2: usize,
    n_occ: usize,
    k: usize,
    pairs: usize,
    ni: i32,
    pi: i32,
    n2i: i32,
    coulomb: &'a [CoulombPair<'a>],
    store: Store<'a>,
}

/// The records a call formed, the kept pairs with their work, and the
/// atoms' blocks: each aux atom's shells and functions, each atom's
/// orbital functions.
struct Records<'a> {
    d: &'a EriDims,
    aux: &'a BasisSet,
    kept: &'a [Vec<[i32; 4]>],
    bra_recs: &'a [usize],
    bra: &'a BraRecords<'a>,
    aux_dev: &'a DeviceScratch<'a, f64>,
    aux_rec: &'a [i32],
    aux_sph: &'a [i32],
    aux_atoms: &'a [(Range<usize>, Range<usize>)],
    orbital: &'a [Range<usize>],
}

/// 1. Each pair's density symmetrised, into the card's `ds`.
fn symmetrized(card: &mut Card<'_>, call: &Call<'_>) -> Status {
    let (n, n2) = (call.n, call.n2);
    for (r, (_, density)) in call.coulomb.iter().enumerate() {
        fb_recipes::symmetrize(
            card.gpu,
            n,
            (0.5, Parity::Symmetric),
            density,
            &mut part_mut(&mut card.ds, r * n2, n2),
        )?;
    }
    Ok(())
}

/// One aux atom against a run: its `nb` functions, `nbi` as the BLAS takes
/// it, and `whole`, whether the atom is in the run.
struct Block {
    atom: usize,
    nb: usize,
    nbi: i32,
    whole: bool,
}

/// One run of atoms' columns into `slab`: every aux atom's weight, its
/// walk, and its X against the weight onto the run's coordinates.
fn run_slab(
    card: &mut Card<'_>,
    call: &Call<'_>,
    recs: &Records<'_>,
    run: &Range<usize>,
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, orbital) = (call.n, recs.orbital);
    // The run's orbital rows, and the kept pairs with a shell on
    // them: all an aux atom outside the run reads of X.
    let rows_of_run = orbital[run.start].start..orbital[run.end - 1].end;
    let run_kept = kept_on(recs.kept, &rows_of_run);
    for (block_atom, (shells, funcs)) in recs.aux_atoms.iter().enumerate() {
        let nb = funcs.len();
        if nb == 0 {
            continue;
        }
        // 2. B's weight.
        let nbi = blas_extent("nb", nb)?;
        block_weight(card, call, funcs, nbi)?;

        // 3. The walk.
        let whole = run.contains(&block_atom);
        let (bk, br) = if whole {
            (recs.kept, 0..n)
        } else {
            (&run_kept[..], rows_of_run.clone())
        };
        derivative_block(
            card.gpu,
            card.ring,
            (recs.d, recs.aux, bk, recs.bra_recs),
            (recs.bra, recs.aux_dev, recs.aux_rec, recs.aux_sph),
            (shells, funcs, br, false),
            (&mut *card.pinned, &card.l.p, card.l.h_cells),
            &mut card.cells,
            &mut card.x,
        )?;
        let block = Block {
            atom: block_atom,
            nb,
            nbi,
            whole,
        };
        contract(card, call, &block, run, orbital, slab)?;
    }
    Ok(())
}

/// An aux atom's weight into the card's `g`: its rows of the store and of
/// the pairs' vectors staged and up, [`weight`], then the pairs' term.
fn block_weight(card: &mut Card<'_>, call: &Call<'_>, funcs: &Range<usize>, nbi: i32) -> Status {
    let (gpu, ring, l) = (card.gpu, card.ring, card.l);
    let (nb, p0) = (funcs.len(), funcs.start);
    let (len_s, len_v) = (nb * call.n_occ * call.k, nb * call.pairs);
    let mut h_s = card.pinned.tenant(&l.p.span::<f64>(l.h_s, len_s));
    for (to, column) in h_s.chunks_mut(nb).zip(call.store.slab.chunks(call.q)) {
        to.copy_from_slice(&column[p0..p0 + nb]);
    }
    let mut h_v = card.pinned.tenant(&l.p.span::<f64>(l.h_v, len_v));
    for (to, (v, _)) in h_v.chunks_mut(nb).zip(call.coulomb) {
        to.copy_from_slice(&v[p0..p0 + nb]);
    }
    // Up on the ring stream behind gpu0's work so far, which
    // last read the rows, and joined back before the gemms.
    ring.fork_from(gpu.stream())?;
    let s_up = ring
        .stream()
        .upload(&mut part_mut(&mut card.sb, 0, len_s), h_s)?;
    let v_up = ring
        .stream()
        .upload(&mut part_mut(&mut card.vb, 0, len_v), h_v)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    drop(ring_wait!(s_up)?);
    drop(ring_wait!(v_up)?);
    weight(
        gpu,
        call,
        nb,
        &part(&card.sb, 0, len_s),
        &mut card.h,
        &mut card.g,
    )?;
    // The pairs: G += Σ_r d_r ⊗ vec ½ (D_r + D_rᵀ).
    gpu.gemm(
        OP_N,
        OP_T,
        nbi,
        call.n2i,
        call.pi,
        1.0,
        &part(&card.vb, 0, len_v),
        nbi,
        &card.ds,
        call.n2i,
        1.0,
        &mut card.g,
        nbi,
    )
}

/// An aux atom's X against its weight onto the run's columns of `slab`,
/// a coordinate at a time.
fn contract(
    card: &Card<'_>,
    call: &Call<'_>,
    block: &Block,
    run: &Range<usize>,
    orbital: &[Range<usize>],
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (gpu, n, n2, ni) = (card.gpu, call.n, call.n2, call.ni);
    let Block {
        atom: block_atom,
        nb,
        nbi,
        whole,
    } = *block;
    let gb = part(&card.g, 0, nb * n2);
    for kc in 0..3 {
        let xk = part(&card.x, kc * n2 * nb, n2 * nb);
        // [P on A]: every row, onto the block's own atom's
        // coordinate; [m on A] and [n on A]: each run atom's
        // rows, off its own.
        let terms = (whole.then_some((block_atom, 0..n, 1.0)).into_iter())
            .chain(run.clone().map(|a| (a, orbital[a].clone(), -1.0)));
        for (a, rows, alpha) in terms {
            if rows.is_empty() {
                continue;
            }
            let at = (3 * (a - run.start) + kc) * n2;
            let mut z = part_mut(slab, at, n2);
            // X_mn: Z[rows, :] += alpha X[:, rows]ᵀ G over (P, n).
            let nbi_ni = blas_extent("nb * n", nb * n)?;
            gpu.gemm(
                OP_T,
                OP_N,
                blas_extent("rows.len()", rows.len())?,
                ni,
                nbi_ni,
                alpha,
                &part(&xk, nb * n * rows.start, nb * n * rows.len()),
                nbi_ni,
                &gb,
                nbi_ni,
                1.0,
                &mut part_mut(&mut z, rows.start, n2 - rows.start),
                ni,
            )?;
            // X_nm: Z += alpha X_nᵀ G_n over P, a row n at a time.
            for row in rows {
                let at = nb * n * row;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    ni,
                    nbi,
                    alpha,
                    &part(&xk, at, nb * n),
                    nbi,
                    &part(&gb, at, nb * n),
                    nbi,
                    1.0,
                    &mut z,
                    ni,
                )?;
            }
        }
    }
    Ok(())
}

/// An aux atom's weight from the store alone, into `g`:
/// `G_P,nm = s Σ_ip S_P,ip (L_ni R_mp + L_mi R_np)` at `P + nb (n + n_ao m)`,
/// with `sb` the atom's `nb` rows of the store at `P + nb (i + n_occ p)`.
/// Each half is a gemm or a strided-batched gemm into `h` and a
/// strided-batched gemm a column m out of it:
/// `H1_(P,i),m = Σ_p S_P,ip R_mp` then `Σ_i H1_m L_ni`; and
/// `H2_P,m,p = Σ_i S_P,ip L_mi` then `Σ_p H2_m R_np`.
fn weight(
    gpu: &GpuResources,
    call: &Call<'_>,
    nb: usize,
    sb: &Part<'_, f64>,
    h: &mut DeviceTenant<f64>,
    g: &mut DeviceTenant<f64>,
) -> Status {
    let (n, n_occ, k) = (call.n, call.n_occ, call.k);
    let (left, right, scale) = (&call.store.left, &call.store.right, call.store.scale);
    let (ni, nbi, oi, ki) = (
        blas_extent("n", n)?,
        blas_extent("nb", nb)?,
        blas_extent("n_occ", n_occ)?,
        blas_extent("k", k)?,
    );
    let (nb_n, nb_o) = (
        i64::from(nbi) * i64::from(ni),
        i64::from(nbi) * i64::from(oi),
    );
    // H1 at (P + nb i) + nb n_occ m.
    let nbi_oi = blas_extent("nb * n_occ", nb * n_occ)?;
    gpu.gemm(
        OP_N,
        OP_T,
        nbi_oi,
        ni,
        ki,
        1.0,
        sb,
        nbi_oi,
        right,
        ni,
        0.0,
        &mut part_mut(h, 0, nb * n_occ * n),
        nbi_oi,
    )?;
    // G_m = s H1_m Lᵀ, nb × n_ao a column m.
    gpu.gemm_strided_batched(
        OP_N,
        OP_T,
        nbi,
        ni,
        oi,
        scale,
        &part(h, 0, nb * n_occ * n),
        nbi,
        nb_o,
        left,
        ni,
        0,
        0.0,
        &mut part_mut(g, 0, nb * n * n),
        nbi,
        nb_n,
        ni,
    )?;
    // H2 at P + nb (m + n_ao p): S_p Lᵀ, a column p at a time.
    gpu.gemm_strided_batched(
        OP_N,
        OP_T,
        nbi,
        ni,
        oi,
        1.0,
        sb,
        nbi,
        nb_o,
        left,
        ni,
        0,
        0.0,
        &mut part_mut(h, 0, nb * n * k),
        nbi,
        nb_n,
        ki,
    )?;
    // G_m += s H2_m Rᵀ, H2_m the nb × k at stride nb n_ao from P + nb m.
    gpu.gemm_strided_batched(
        OP_N,
        OP_T,
        nbi,
        ni,
        ki,
        scale,
        &part(h, 0, nb * n * k),
        blas_extent("nb * n", nb * n)?,
        i64::from(nbi),
        right,
        ni,
        0,
        1.0,
        &mut part_mut(g, 0, nb * n * n),
        nbi,
        nb_n,
        ni,
    )
}

#[cfg(test)]
mod tests {
    //! The call's least against its ERI buffer, and the plan's refusal
    //! (host arithmetic, no device).

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// A plan at [`EriManager::lambda_derivative_least`] is taken, one with
    /// the key unset too, and one a byte under it is refused
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the least takes: water in cc-pVDZ with cc-pVDZ-JKFIT, its five
    /// occupied orbitals against all twenty-four, two pairs. The least
    /// grows with the store's columns.
    #[test]
    fn a_plan_a_byte_under_the_least_is_refused_by_name() {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
        let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
        let d = &EriDims::count(&basis, Some(&aux));
        let least = EriManager::lambda_derivative_least(d, &aux, (5, 24), 2);
        assert!(least.0 > EriManager::lambda_derivative_least(d, &aux, (5, 5), 2).0);
        let limit = least.0 as u64;
        let fits = |limit| EriManager::lambda_derivative_fits(d, &aux, (5, 24), 2, limit);
        fits(Some(limit)).expect("the least limit holds the call");
        fits(None).expect("an unset key is raised to the least");
        let error = fits(Some(limit - 1)).expect_err("a byte under the least");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
            "{text}"
        );
    }
}
