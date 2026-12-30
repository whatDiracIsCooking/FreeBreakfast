//! The cubic's first-order pass: a coordinate's store formed on gpu0, and the
//! explicit pass and cross terms at it, a run of coordinates at a time.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceTenant, LockId, ManagerId};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part,
    PartMut, Ring, blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;

use super::{CrossSide, HessianInto, MAX_DENSITIES, System};
use crate::df_eri::gradient::{Bases, Columns, CoulombPair, ResidentScratch, Store};
use crate::df_eri::jk_derivative::atom_blocks;
use crate::df_eri::layout::Regions;
use crate::df_eri::{EriDims, EriManager, GPU0};

/// The ERI buffer and its staging while a coordinate's store is formed:
/// the fitted pairs c, `M^z c` and then `L⁻¹ M^z c`, and the two parts
/// solved together, `L⁻ᵀ X` and `L⁻ᵀ (B^[z] − ½ L⁻¹ M^z c)`, each
/// `n_aux n_occ²`; pinned, one column of them, `n_aux n_occ`.
struct StoreLayout {
    r: Regions,
    p: Regions,
    c: usize,
    t: usize,
    yw: usize,
    h_col: usize,
}

fn store_layout(d: &EriDims, o: usize) -> StoreLayout {
    let blk = d.n_aux * o * o;
    let (mut r, mut p) = (Regions::default(), Regions::default());
    StoreLayout {
        c: r.add::<f64>(blk),
        t: r.add::<f64>(blk),
        yw: r.add::<f64>(2 * blk),
        h_col: p.add::<f64>(d.n_aux * o),
        r,
        p,
    }
}

/// The atoms whose coordinates `coordinates` lie on.
fn atoms_of(coordinates: &Range<usize>) -> Range<usize> {
    coordinates.start / 3..(coordinates.end - 1) / 3 + 1
}

/// A coordinate's inputs of [`EriManager::first_order_store`].
struct StoreOf<'a> {
    /// The coordinate, `3 A + k`.
    z: usize,
    /// The aux functions on its atom.
    pa: &'a Range<usize>,
    /// The fitted pairs c, `n_aux n_occ²` on the host.
    c: &'a [f64],
    /// `X = (C | B | C^z)`, laid out as c.
    x: &'a [f64],
    /// `n_occ`.
    o: usize,
    /// `B^[z]`, the coordinate's fitted derivative block on gpu0.
    bz: Part<'a, f64>,
    /// `M¹` on gpu0.
    m1: Part<'a, f64>,
}

/// What the coordinates of one [`EriManager::cubic_first_order`] run read
/// and write: the fit, the caller's work cut into its parts, and the
/// accumulators.
struct Coordinates<'a> {
    /// `n_ao`, `n_aux`, `n_occ`, a block `n_aux n_occ²` and a slice
    /// `(3 n_atom)²`.
    n: usize,
    q: usize,
    o: usize,
    blk: usize,
    slice: usize,
    /// The coordinates whose explicit passes share a launch; one with the
    /// cross terms.
    slots: usize,
    /// The atoms the run lies on.
    atoms: Range<usize>,
    /// The fit: c and d on the host, C and `D = 2 C Cᵀ` on gpu0.
    c: &'a [f64],
    dv: &'a [f64],
    c_o: Part<'a, f64>,
    density: Part<'a, f64>,
    /// `M¹` on gpu0.
    m1: Part<'a, f64>,
    /// The run's `C^z`, `n_ao × n_occ` a coordinate.
    first_order: Part<'a, f64>,
    /// The device work: the run's derivative blocks, the cross store's
    /// right factors `[C | C]`, the partner's `[2 C^z | 0]`, each slot's
    /// explicit `[C^z | C]`, and each slot's `D^z`.
    blocks: Part<'a, f64>,
    r_a: PartMut<'a, f64>,
    r_x: PartMut<'a, f64>,
    r_e: PartMut<'a, f64>,
    d_z: PartMut<'a, f64>,
    /// The host work: X, the partner `[2 c^z_U | c^z_R]`, the cross store
    /// `[c | c]`, and each slot's explicit store `[2 c | c^z]`.
    x: &'a mut [f64],
    s_x: &'a mut [f64],
    s_a: &'a mut [f64],
    s_e: &'a mut [f64],
    /// The caller's accumulators: the explicit term and exchange's apart,
    /// the cross terms' `[coulomb, exchange]`, `d^z` and `c^z`.
    three_center: Option<&'a mut [f64]>,
    exchange: Option<&'a mut [f64]>,
    cross: Option<[&'a mut [f64]; 2]>,
    fitted: &'a mut [f64],
    stores: &'a mut [f64],
}

impl Coordinates<'_> {
    /// Seeds what every coordinate reads: each slot's explicit store's
    /// `2 c` with the explicit pass asked, and with the cross terms the
    /// cross store `[c | c]` and its factors `[C | C]`.
    fn seed(&mut self, gpu: &GpuResources) -> Status {
        let (blk, no) = (self.blk, self.n * self.o);
        if self.three_center.is_some() {
            for slot in self.s_e.chunks_mut(2 * blk) {
                slot[..blk]
                    .iter_mut()
                    .zip(self.c)
                    .for_each(|(t, v)| *t = 2.0 * v);
            }
        }
        if self.cross.is_some() {
            (self.s_a.chunks_mut(blk)).for_each(|to| to.copy_from_slice(self.c));
            for half in 0..2 {
                gpu.stream()
                    .copy_device(&mut part_mut(&mut self.r_a, half * no, no), &self.c_o)?;
            }
        }
        Ok(())
    }

    /// Forms the run's `zl`-th coordinate's `D^z = 2 (C^z Cᵀ + C C^zᵀ)` in
    /// its slot, the factors `[C^z | C]` and, for the cross terms,
    /// `[2 C^z | 0]`, beside the partner's `2 c^z_U`.
    fn factors(&mut self, gpu: &GpuResources, zl: usize) -> Status {
        let (n, o, blk) = (self.n, self.o, self.blk);
        let no = n * o;
        let slot = zl % self.slots;
        let (cz, c_o) = (part(&self.first_order, no * zl, no), self.c_o);
        let (ni, oi) = (blas_extent("n", n)?, blas_extent("o", o)?);
        let mut d_zs = part_mut(&mut self.d_z, n * n * slot, n * n);
        for (first, second, beta) in [(&cz, &c_o, 0.0), (&c_o, &cz, 1.0)] {
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 2.0, first, ni, second, ni, beta, &mut d_zs, ni,
            )?;
        }
        let at = 2 * no * slot;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.r_e, at, no), &cz)?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.r_e, at + no, no), &c_o)?;
        if self.cross.is_some() {
            self.s_x[..blk].iter_mut().for_each(|v| *v *= 2.0);
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                oi,
                2.0,
                &cz,
                ni,
                0.0,
                &cz,
                ni,
                &mut part_mut(&mut self.r_x, 0, no),
                ni,
            )?;
            gpu.stream().zero(&mut part_mut(&mut self.r_x, no, no))?;
        }
        Ok(())
    }
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::cubic_first_order`] at
    /// `n_occ` occupied orbitals on `n_gpus` GPUs, at a run of one
    /// coordinate: the most any of its passes takes, the explicit pass at
    /// a store of `n_occ × 2 n_occ` and two Coulomb pairs
    /// ([`Self::three_center_least`]), the cross terms with a partner of
    /// their own ([`Self::hessian_least`] at two columns), the zeroth-order
    /// transform and the fitted derivative transform between the occupied
    /// orbitals, and a coordinate's store formed on gpu0, `4 n_aux n_occ²`
    /// doubles and one column pinned. What a plan that calls it hands
    /// [`Self::new`] as its `least`; a wider run takes nothing more of the
    /// ERI buffer, since its blocks are the caller's
    /// ([`Self::cubic_first_order_work`]).
    #[must_use]
    pub fn cubic_first_order_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        n_gpus: usize,
    ) -> (usize, usize) {
        let o = n_occ;
        let s = store_layout(dims, o);
        [
            Self::three_center_least(dims, aux, Columns::new(o, 2 * o), 2, n_gpus),
            Self::hessian_least(dims, aux, o, 2),
            Self::transform_least(dims, (o, o)),
            Self::transform_derivative_least(dims, aux, (o, o)),
            (s.r.bytes(), s.p.bytes()),
        ]
        .into_iter()
        .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)))
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under
    /// [`Self::cubic_first_order_least`], or whose store passes a BLAS
    /// call's 32-bit extent: the plan's question at a run of one
    /// coordinate, which a caller's `mem_budget` asks before any device
    /// work. With the key unset only the extent is asked: the buffer is
    /// raised to the least ("Sizing", on [`EriManager`]).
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
    /// let least = EriManager::cubic_first_order_least(&dims, &aux, 4, 1).0 as u64;
    /// let fits = |limit| EriManager::cubic_first_order_fits(&dims, &aux, 4, 1, limit);
    /// assert!(fits(Some(least)).is_ok());
    /// assert!(fits(Some(least - 1)).is_err());
    /// assert!(fits(None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// of the least; or naming the extent past 32 bits.
    pub fn cubic_first_order_fits(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        n_gpus: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::cubic_first_order_least(dims, aux, n_occ, n_gpus).0;
        if let Some(limit) = mem_per_gpu
            && limit < least as u64
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the cubic's first-order explicit pass and cross \
                 terms over {n_occ} occupied orbitals take {least} bytes of the ERI buffer at a \
                 run of one coordinate; raise it"
            )));
        }
        let wide = (2 * dims.n_aux)
            .checked_mul(n_occ * n_occ)
            .is_some_and(|e| e <= i32::MAX as usize);
        if !wide {
            return Err(Error::unsupported(format!(
                "eri: the cubic's first-order store over {n_occ} occupied orbitals has an extent \
                 past the 32-bit indices of its BLAS calls"
            )));
        }
        Ok(())
    }

    /// The caller's buffers of [`Self::cubic_first_order`] at runs of at
    /// most `width` coordinates of `n_atom` atoms and `n_occ` occupied
    /// orbitals, `(device, host)` doubles: on gpu0, the fitted derivative
    /// blocks of the atoms such a run lies on (three a atom, `n_aux n_occ²`
    /// each), two right factors `n_ao × 2 n_occ` and, for each of `m`
    /// coordinates whose explicit passes share a launch, its own `n_ao × 2
    /// n_occ` and `D^z`, `n_ao²`; on the host, five blocks of `n_aux n_occ²`,
    /// the zeroth-order transform's and two stores of two blocks each, and
    /// each of the `m` coordinates' explicit store of two. `m` is the width,
    /// at most `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`.
    #[must_use]
    pub fn cubic_first_order_work(
        dims: &EriDims,
        n_atom: usize,
        n_occ: usize,
        width: usize,
    ) -> (usize, usize) {
        let (n, blk) = (dims.n_ao, dims.n_aux * n_occ * n_occ);
        // A run of w coordinates lies on at most ⌊(w + 4) / 3⌋ atoms.
        let atoms = ((width + 4) / 3).min(n_atom);
        let m = width.clamp(1, MAX_DENSITIES);
        (
            3 * atoms * blk + 4 * n * n_occ + m * (2 * n * n_occ + n * n),
            (5 + 2 * m) * blk,
        )
    }

    /// The cubic's first-order explicit pass and cross terms over a run of
    /// coordinates z (`docs/cubic.md`, "The passes", items 2 and 3): the
    /// derivative along z, at fixed integrals, of [`Self::hessian`]'s
    /// explicit term and cross terms at the DF-RHF Hessian's stores, slice z
    /// of each `(3 n_atom)³` accumulator. With C the occupied orbitals,
    /// `C^z = C U^z_o` their first order, and the fit's d and c,
    ///
    /// ```text
    /// Γ^z_P  = d^z_P D + d_P D^z − 2 (c_P(C^z, C) + c_P(C, C^z) + c^z_P(C, C))
    /// D^z    = 2 (C^z Cᵀ + C C^zᵀ),   d^z = 2 Σ_i c^z_ii
    /// c^z    = c^z_U + c^z_Uᵀ + c^z_R
    /// c^z_U  = M⁻¹ (C | ·P | C^z)                              the orbitals' part
    /// c^z_R  = L⁻ᵀ r^z = M⁻¹ (T^z − M^z c)                     the integrals' part
    /// ```
    ///
    /// `docs/cubic.md`'s `c^x_ij = M⁻¹ (R^x_ij + (U^xᵀ T + Tᵀ U^x)_ij)`.
    /// Slice z of `into.three_center` is `Σ Γ^z d²(mn|P)/dR_x dR_y`, and of
    /// `into.cross` the derivative of the cross terms' Coulomb `t^xᵀ t^y`
    /// and exchange `−2 Σ_ij r^xᵀ_ij r^y_ij`, `t^x` and `r^x` at
    /// `(C(δ), c(δ), d(δ))`: `t'^xᵀ t^y + t^xᵀ t'^y` and `−2 Σ (r'^x · r^y +
    /// r^x · r'^y)`, `t' = L⁻¹ (g^x(D^z) − M^x d^z)` and `r' = L⁻¹
    /// (T^x[C^z, C] + T^x[C, C^z] − M^x c^z)`.
    ///
    /// `fit` is `((c, d), C, D)`: c the fitted occupied pairs on the host,
    /// `n_aux × n_occ × n_occ` as [`Self::hessian`]'s store, d `2 Σ_i c_ii`,
    /// C `n_ao × n_occ` and `D = 2 C Cᵀ` on gpu0. `m1` is `M¹` on gpu0, as
    /// [`HessianInto::cross`] takes it. `first_order` is the run's `C^z`,
    /// `n_ao × n_occ` a coordinate in the run's order on gpu0: the caller's
    /// `C U^z_o`, U^z's occupied columns, `−½ S^z` on the occupied rows
    /// and the CPHF's solution on the virtual. `scratch` is the Hessian's
    /// resident scratch, carved at two Coulomb pairs
    /// ([`Self::hessian_scratch`]), then the fitted derivative transform's
    /// ([`Self::transform_derivative_scratch`]) past it on gpu0. `work` is
    /// the caller's `(device, host)` buffers of
    /// [`Self::cubic_first_order_work`] at the run's width, the device one
    /// on gpu0: the run's derivative blocks, the factors and `D^z`, and on
    /// the host each coordinate's stores, which the explicit pass reads
    /// from there as it reads the Hessian's. It takes no lock: the GPU
    /// guards and the manager's come in `held`. It writes `into` and the
    /// work, and keeps nothing of the caller's.
    ///
    /// `into` is the caller's accumulators on the host, `((three_center,
    /// exchange), [coulomb, exchange], d^z, c^z)`, of which the call writes
    /// its run's slices alone: `Σ Γ^z d²(mn|P)/dR_x dR_y`, `(3 n_atom)³`
    /// hartree/bohr³, slice z at `z (3 n_atom)²` and its element `(x, y)`
    /// at `x 3 n_atom + y`, over the whole Γ^z or, with the second given,
    /// over the Coulomb pairs' part there and the stores' in the second, as
    /// [`HessianInto::exchange`]; the cross terms' derivative, Coulomb's
    /// and exchange's, each laid out as the first; `d^z`, `n_aux × 3
    /// n_atom`, column z at `z n_aux`; and the run's fitted first-order
    /// pairs `c^z`, `n_aux × n_occ²` a coordinate in the run's order, pair
    /// `(i, j)` at column `i + n_occ j` as c's, which the caller's metric
    /// weight `Σ_ij (c^z_ij c_ijᵀ + c_ij c^zᵀ_ij)` reads. The first two
    /// are each the caller's to ask: without the cross terms their walk is
    /// not made, and without the explicit pass too the call is the run's
    /// fit alone, `d^z` and `c^z`, its derivative blocks, transforms and
    /// stores.
    ///
    /// # The call
    ///
    /// 1. **The run's derivative blocks**: [`Self::transform_derivative`]
    ///    between C and C over the atoms the run lies on, one run of them,
    ///    `B^[z] = r^z + ½ m^z B` in the work.
    /// 2. **Each coordinate z**, in order:
    ///    - [`Self::transform`] between `C^z` and C, `X = (C | B | C^z)`;
    ///    - on gpu0 in the ERI buffer, `M^z c` by two gemms from `M¹`'s rows
    ///      on z's atom, `L⁻¹` on it, then `L⁻ᵀ` over `[X, B^[z] − ½ L⁻¹ M^z
    ///      c]` at once: `c^z_U` and `c^z_R`, down to the host, where `c^z`
    ///      and `d^z` are summed;
    ///    - with the explicit pass asked, `D^z` by two gemms, the right
    ///      factors, and one [`Self::hessian`] call: the explicit pass over
    ///      the store `[2 c | c^z]` between C and `[C^z | C]` at s = −1 and
    ///      the pairs `(d^z, D)` and `(d, D^z)`, which is Γ^z since `(mn|P)`
    ///      is symmetric in m and n; and, asked, the cross terms of the
    ///      store `[c | c]` between C and `[C | C]` with `(d, D)` against the
    ///      partner
    ///      `[2 c^z_U | c^z_R]` between C and `[2 C^z | 0]` with
    ///      `(d^z, D^z)`, half the derivative: the partner's r is `r'` (its
    ///      second block's zero factor leaves `−L⁻¹ M^x c^z_R`), paired with
    ///      `r` twice. Its cross slices are doubled.
    /// 3. **Without the cross terms**, the explicit passes share launches:
    ///    each coordinate's store, right factor and `D^z` fill a
    ///    slot of the work, and once `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`
    ///    slots are full, or the run ends, one [`Self::hessian_run`] takes
    ///    their Γ^z as the densities of `ssd2eri3`'s several-density form, the
    ///    second-derivative integrals formed once for all of them; each
    ///    coordinate's slice is the one its own [`Self::hessian`] call
    ///    gives, but for the order of the kernels' adds.
    ///
    /// Every pass is the Hessian's or a transform's, dealt across the GPUs
    /// as theirs are, so no sum depends on the device count, and a
    /// coordinate's slices do not depend on the run it is in but by the
    /// order of the derivative kernels' atomic adds. A coordinate costs a
    /// transform, an explicit pass at twice the Hessian's store (a share of
    /// one, without the cross terms), and a cross
    /// walk at twice its columns on two sides, each pass as asked; the
    /// run's derivative transform is paid once.
    ///
    /// # Errors
    /// What each pass returns: a launch's, a copy's or the library's
    /// failure, `Unsupported` past the derivative kernels' reach
    /// ([`Self::derivatives_reach`]), or when the ERI buffer holds no batch
    /// of one of them; and `Unsupported` when it does not hold a
    /// coordinate's store: make the manager with
    /// [`Self::cubic_first_order_least`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved either scratch,
    /// or the Hessian's at another count of Coulomb pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        fit.1.len().is_multiple_of(dims.n_ao)
            && lt!(0, fit.1.len())
            && 2 * fit.1.len() <= dims.n_ao * dims.n_ao,
        "C is n_ao × n_occ, n_occ at least 1 and 2 n_occ at most n_ao"
    )]
    #[debug_requires(
        fit.0.0.len() * dims.n_ao * dims.n_ao == dims.n_aux * fit.1.len() * fit.1.len()
            && fit.0.1.len() == dims.n_aux
            && fit.2.len() == dims.n_ao * dims.n_ao,
        "c is n_aux × n_occ × n_occ, d n_aux and D n_ao²"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(
        lt!(run.0.start, run.0.end) && le!(run.0.end, 3 * bases.basis.natoms() as usize),
        "the run is at least one of the molecule's coordinates"
    )]
    #[debug_requires(
        eq!(run.1.len(), fit.1.len() * run.0.len()),
        "the first order is n_ao × n_occ a coordinate of the run"
    )]
    #[debug_requires(
        le!(
            3 * atoms_of(&run.0).len() * dims.n_aux * (fit.1.len() / dims.n_ao).pow(2)
                + 4 * fit.1.len()
                + run.0.len().min(MAX_DENSITIES) * (2 * fit.1.len() + dims.n_ao * dims.n_ao),
            work.0.len()
        ) && le!(
            (5 + 2 * run.0.len().min(MAX_DENSITIES))
                * dims.n_aux
                * (fit.1.len() / dims.n_ao).pow(2),
            work.1.len()
        ),
        "the work holds the run's blocks, factors and D^z, and its store blocks"
    )]
    #[debug_requires(
        into.0.as_ref().is_none_or(|(t, e)| {
            t.len() == (3 * bases.basis.natoms() as usize).pow(3)
                && e.as_ref().is_none_or(|e| e.len() == t.len())
        }) && into.1.as_ref().is_none_or(|[j, k]| {
            j.len() == (3 * bases.basis.natoms() as usize).pow(3) && k.len() == j.len()
        }) && into.2.len() == 3 * bases.basis.natoms() as usize * dims.n_aux,
        "each term asked is (3 n_atom)³ and d^z n_aux × 3 n_atom"
    )]
    #[debug_requires(
        into.0.is_some() || into.1.is_none(),
        "the cross terms are asked with the explicit pass"
    )]
    #[debug_requires(
        into.3.len() * dims.n_ao * dims.n_ao
            == dims.n_aux * fit.1.len() * fit.1.len() * run.0.len(),
        "c^z is n_aux × n_occ² a coordinate of the run"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::cubic_first_order_least(dims, bases.aux, fit.1.len() / dims.n_ao, 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::cubic_first_order_least(dims, bases.aux, fit.1.len() / dims.n_ao, 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn cubic_first_order(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: [&mut ResidentScratch<'_>; 2],
        fit: ((&[f64], &[f64]), Part<'_, f64>, Part<'_, f64>),
        m1: Part<'_, f64>,
        run: (Range<usize>, Part<'_, f64>),
        work: (&mut impl DeviceSliceMut<f64>, &mut [f64]),
        into: (
            Option<(&mut [f64], Option<&mut [f64]>)>,
            Option<[&mut [f64]; 2]>,
            &mut [f64],
            &mut [f64],
        ),
    ) -> Status {
        let d = dims;
        let ((c, dv), c_o, density) = fit;
        let (coordinates, first_order) = run;
        let (dev, host) = work;
        let [h_scratch, t_scratch] = scratch;
        let (n, q) = (d.n_ao, d.n_aux);
        let o = c_o.len() / n;
        let (no, blk) = (n * o, q * o * o);
        let n3 = 3 * bases.basis.natoms() as usize;
        let atoms = atoms_of(&coordinates);

        // The explicit passes share launches, a slot a coordinate, unless the
        // cross terms are asked, which go a coordinate a Hessian call.
        let (explicit, cross, fitted, stores) = into;
        let slots = if cross.is_some() {
            1
        } else {
            coordinates.len().min(MAX_DENSITIES)
        };

        // The work: the run's derivative blocks, then the cross store's and
        // the partner's right factors, and each slot's explicit right factor
        // and D^z.
        let blocks_len = 3 * atoms.len() * blk;
        let (mut blocks, mut rest) = split_at_mut(&mut *dev, blocks_len);
        let (r_a, mut rest) = split_at_mut(&mut rest, 2 * no);
        let (r_x, mut rest) = split_at_mut(&mut rest, 2 * no);
        let (r_e, mut d_z) = split_at_mut(&mut rest, 2 * no * slots);
        let d_z = part_mut(&mut d_z, 0, n * n * slots);
        // The host's: X, the partner [2 c^z_U | c^z_R] and the cross store
        // [c | c], then each slot's explicit store [2 c | c^z].
        let (x, rest) = host.split_at_mut(blk);
        let (s_x, rest) = rest.split_at_mut(2 * blk);
        let (s_a, rest) = rest.split_at_mut(2 * blk);
        let s_e = &mut rest[..2 * blk * slots];

        // 1. The run's derivative blocks.
        self.transform_derivative(
            d,
            (bases.basis, bases.aux),
            held,
            t_scratch,
            atoms.clone(),
            (c_o, o),
            (c_o, o),
            m1,
            (&mut blocks, atoms.len()),
            |_, _, _| Ok(()),
        )?;
        let (three_center, exchange) = explicit.map_or((None, None), |(t, e)| (Some(t), e));
        let system = System {
            d,
            basis: bases.basis,
            aux: bases.aux,
        };
        let mut run = Coordinates {
            n,
            q,
            o,
            blk,
            slice: n3 * n3,
            slots,
            atoms,
            c,
            dv,
            c_o,
            density,
            m1,
            first_order,
            blocks: part(&blocks, 0, blocks_len),
            r_a,
            r_x,
            r_e,
            d_z,
            x,
            s_x,
            s_a,
            s_e,
            three_center,
            exchange,
            cross,
            fitted,
            stores,
        };
        run.seed(held.gpu(GPU0))?;

        let aux_blocks = atom_blocks(bases.aux);
        let last = coordinates.end - 1;
        for (zl, z) in coordinates.enumerate() {
            let stage = fb_core_gpu::scope!("first-order store");
            let slot = zl % slots;
            self.first_order_fit(system, held, &mut run, &aux_blocks[z / 3].1, zl, z)?;
            if run.three_center.is_none() {
                // Neither the explicit pass nor the cross terms: the run's
                // fit alone.
                stage.end([held.gpu(GPU0).stream()])?;
                continue;
            }
            run.factors(held.gpu(GPU0), zl)?;
            stage.end([held.gpu(GPU0).stream()])?;
            if run.cross.is_some() {
                self.first_order_cross(system, held, h_scratch, &mut run, z)?;
            } else if slot + 1 == slots || z == last {
                // The explicit passes of the slots filled so far, once the
                // slots are full or the run ends: a launch over their Γ^z.
                self.first_order_launch(system, held, h_scratch, &mut run, slot, z)?;
            }
        }
        Ok(())
    }

    /// Forms coordinate `z`'s fitted first-order pairs, the run's `zl`-th:
    /// `X = (C | B | C^z)` by the transform, `c^z_U` and `c^z_R` on gpu0
    /// into the partner's two blocks, then on the host `c^z` into its
    /// slot's explicit store and the caller's stores, and `d^z`.
    ///
    /// `pa` is the aux functions on z's atom.
    fn first_order_fit(
        &self,
        system: System<'_>,
        held: &mut Held<'_>,
        run: &mut Coordinates<'_>,
        pa: &Range<usize>,
        zl: usize,
        z: usize,
    ) -> Status {
        let d = system.d;
        let (q, o, blk, no) = (run.q, run.o, run.blk, run.n * run.o);
        let slot = zl % run.slots;
        let cz = part(&run.first_order, no * zl, no);
        // X_Q,ij = (C_i | Q | C^z_j), the store's layout at left C.
        self.transform(
            d,
            system.basis,
            held,
            (cz, o),
            (run.c_o, o),
            (None, &mut *run.x),
        )?;
        // c^z_U and c^z_R on gpu0, into the partner's two blocks.
        let of = StoreOf {
            z,
            pa,
            c: run.c,
            x: &*run.x,
            o,
            bz: part(&run.blocks, (z - 3 * run.atoms.start) * blk, blk),
            m1: run.m1,
        };
        self.first_order_store(d, held.gpu(GPU0), &of, &mut *run.s_x)?;
        let (u, rz) = run.s_x.split_at(blk);
        let fz = &mut run.fitted[q * z..q * (z + 1)];
        fz.fill(0.0);
        let s_z = &mut run.s_e[2 * blk * slot + blk..2 * blk * (slot + 1)];
        for b in 0..o {
            for a in 0..o {
                let (ab, ba) = (q * (a + o * b), q * (b + o * a));
                for p in 0..q {
                    s_z[ab + p] = u[ab + p] + u[ba + p] + rz[ab + p];
                }
            }
        }
        for i in 0..o {
            let ii = q * (i + o * i);
            for p in 0..q {
                fz[p] += 2.0 * s_z[ii + p];
            }
        }
        run.stores[blk * zl..blk * (zl + 1)].copy_from_slice(s_z);
        Ok(())
    }

    /// Runs the explicit passes of the slots filled up to coordinate `z`
    /// at slot `slot`: one [`Self::hessian_run`] over their Γ^z, into
    /// their slices.
    fn first_order_launch(
        &self,
        system: System<'_>,
        held: &mut Held<'_>,
        h_scratch: &mut ResidentScratch<'_>,
        run: &mut Coordinates<'_>,
        slot: usize,
        z: usize,
    ) -> Status {
        let (n, q, blk, slice) = (run.n, run.q, run.blk, run.slice);
        let no = n * run.o;
        let Some(three_center) = run.three_center.as_deref_mut() else {
            return Ok(());
        };
        let z0 = z - slot;
        let (fitted, density, dv, c_o) = (&*run.fitted, run.density, run.dv, run.c_o);
        let (d_z, r_e) = (&run.d_z, &run.r_e);
        let densities: Vec<_> = (z0..=z)
            .enumerate()
            .map(|(i, zi)| {
                let pairs: [CoulombPair<'_>; 2] = [
                    (&fitted[q * zi..q * (zi + 1)], density),
                    (dv, part(d_z, n * n * i, n * n)),
                ];
                (pairs, part(r_e, 2 * no * i, 2 * no))
            })
            .collect();
        let range = slice * z0..slice * (z + 1);
        let stores: Vec<_> = (densities.iter().zip(run.s_e.chunks(2 * blk)))
            .map(|((pairs, right), slab)| (Store::new(slab, c_o, *right, -1.0), &pairs[..]))
            .collect();
        self.hessian_run(
            system.d,
            Bases::new(system.basis, system.aux),
            held,
            h_scratch,
            &stores,
            (
                &mut three_center[range.clone()],
                run.exchange.as_mut().map(|h| &mut h[range]),
            ),
        )
    }

    /// Runs coordinate `z`'s explicit pass at Γ^z and the cross terms'
    /// derivative, one [`Self::hessian`] call, and doubles its cross
    /// slices.
    fn first_order_cross(
        &self,
        system: System<'_>,
        held: &mut Held<'_>,
        h_scratch: &mut ResidentScratch<'_>,
        run: &mut Coordinates<'_>,
        z: usize,
    ) -> Status {
        let (n, q, blk, slice) = (run.n, run.q, run.blk, run.slice);
        let no = n * run.o;
        let (Some(three_center), Some([j, k])) =
            (run.three_center.as_deref_mut(), run.cross.as_mut())
        else {
            return Ok(());
        };
        let (c_o, density, dv) = (run.c_o, run.density, run.dv);
        let at = z * slice;
        let (dz_host, dz_dev) = (&run.fitted[q * z..q * (z + 1)], part(&run.d_z, 0, n * n));
        let (r_a, r_e, r_x) = (
            part(&run.r_a, 0, 2 * no),
            part(&run.r_e, 0, 2 * no),
            part(&run.r_x, 0, 2 * no),
        );
        let side_a = CrossSide {
            slab: &*run.s_a,
            left: c_o,
            right: r_a,
            coulomb: (dv, density),
        };
        let side_x = CrossSide {
            slab: &*run.s_x,
            left: c_o,
            right: r_x,
            coulomb: (dz_host, dz_dev),
        };
        let (j, k) = (&mut j[at..at + slice], &mut k[at..at + slice]);
        self.hessian(
            system.d,
            Bases::new(system.basis, system.aux),
            held,
            h_scratch,
            &[(dz_host, density), (dv, dz_dev)],
            Store {
                slab: &run.s_e[..2 * blk],
                left: c_o,
                right: r_e,
                scale: -1.0,
            },
            HessianInto {
                three_center: &mut three_center[at..at + slice],
                exchange: run.exchange.as_mut().map(|h| &mut h[at..at + slice]),
                gradient: None,
                cross: Some((run.m1, &[[side_a, side_x]], [&mut *j, &mut *k])),
                localized: None,
            },
        )?;
        j.iter_mut().chain(k.iter_mut()).for_each(|v| *v *= 2.0);
        Ok(())
    }

    /// A coordinate z's two parts of `c^z` on gpu0, in the ERI buffer
    /// ([`store_layout`]): `of.c` and `of.x` up a column at a time, `t = M^z c`
    /// from `M¹[k]`'s rows on z's atom's aux functions `of.pa` and their
    /// transpose, `t = L⁻¹ t`, then `w = B^[z] − ½ t` beside `y = X`, and
    /// `L⁻ᵀ` over both; `[y, w]` down into `out`, `2 n_aux n_occ²`.
    fn first_order_store(
        &self,
        d: &EriDims,
        gpu: &GpuResources,
        of: &StoreOf<'_>,
        out: &mut [f64],
    ) -> Status {
        let StoreOf {
            z,
            pa,
            c,
            x,
            o,
            bz,
            m1,
        } = *of;
        let q = d.n_aux;
        let blk = c.len();
        let col = q * o;
        let l = store_layout(d, o);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let st = &mut state[GPU0];
        if l.r.bytes() > st.buf.len() || l.p.bytes() > st.pinned.len() {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: the cubic's first-order store takes {} bytes of the ERI \
                 buffer and {} of its pinned staging, and they hold {} and {}; raise it, and make \
                 the manager with EriManager::cubic_first_order_least",
                l.r.bytes(),
                l.p.bytes(),
                st.buf.len(),
                st.pinned.len()
            )));
        }
        let ring: &ForkStream = &st.ring[0];
        let (buf, pinned) = (&mut st.buf, &mut st.pinned);
        let mut cd = buf.tenant(&l.r.span::<f64>(l.c, blk));
        let mut t = buf.tenant(&l.r.span::<f64>(l.t, blk));
        let mut yw = buf.tenant(&l.r.span::<f64>(l.yw, 2 * blk));
        // c and X up, a column at a time, behind the GPU's work so far.
        let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_col, col));
        for (fork, from, to) in [(true, c, &mut cd), (false, x, &mut yw)] {
            let to = &mut part_mut(&mut *to, 0, col * o);
            h_col = Ring::upload_chunked(gpu.stream(), ring, h_col, &from[..col * o], to, fork)?
                .home()?;
        }
        // t = M^z c: M¹[k]'s rows on the atom against c, and their
        // transpose against c's rows on the atom.
        let (qi, oo) = (blas_extent("q", q)?, blas_extent("o * o", o * o)?);
        let m1k = part(&m1, (z % 3) * q * q, q * q);
        metric_derivative_product(gpu, &m1k, pa, &cd, &mut t, q, o * o)?;
        let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
        let l_fac = &self.l[GPU0];
        fb_recipes::trsm(
            gpu, left, lower, OP_N, non_unit, qi, oo, 1.0, l_fac, qi, &mut t, qi,
        )?;
        // w = B^[z] − ½ L⁻¹ M^z c, then L⁻ᵀ over [X, w].
        gpu.geam(
            OP_N,
            OP_N,
            qi,
            oo,
            1.0,
            &bz,
            qi,
            -0.5,
            &t,
            qi,
            &mut part_mut(&mut yw, blk, blk),
            qi,
        )?;
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_T,
            non_unit,
            qi,
            blas_extent("2 * o * o", 2 * o * o)?,
            1.0,
            l_fac,
            qi,
            &mut yw,
            qi,
        )?;
        // Both down, a column at a time.
        Ring::download_chunked(gpu.stream(), ring, h_col, &yw, &mut out[..2 * col * o]).map(drop)
    }
}

/// Forms `t = M^z c` on the device for a coordinate along `m1k`'s
/// direction: `M¹[k]`'s rows on the atom's aux functions `pa` against c,
/// `n_aux × oo`, and their transpose against c's rows on the atom.
fn metric_derivative_product(
    gpu: &GpuResources,
    m1k: &Part<'_, f64>,
    pa: &Range<usize>,
    cd: &DeviceTenant<f64>,
    t: &mut DeviceTenant<f64>,
    q: usize,
    oo: usize,
) -> Status {
    let blk = q * oo;
    let (qi, oo) = (blas_extent("q", q)?, blas_extent("o * o", oo)?);
    let qa = blas_extent("pa.len()", pa.len())?;
    gpu.gemm(
        OP_T,
        OP_N,
        qi,
        oo,
        qa,
        1.0,
        &part(m1k, pa.start, q * q - pa.start),
        qi,
        &part(cd, pa.start, blk - pa.start),
        qi,
        0.0,
        t,
        qi,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        qa,
        oo,
        qi,
        1.0,
        &part(m1k, pa.start, q * q - pa.start),
        qi,
        cd,
        qi,
        1.0,
        &mut part_mut(t, pa.start, blk - pa.start),
        qi,
    )
}
