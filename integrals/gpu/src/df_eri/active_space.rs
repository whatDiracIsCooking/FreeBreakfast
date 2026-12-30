//! The active-space integrals over density fitting:
//! [`EriManager::active_space`], what a CASCI diagonalizes over and a
//! CASSCF rebuilds each macro iteration, from the manager's own passes, a
//! J/K call ([`EriManager::build_jk`]) and the orbital-block transform
//! ([`EriManager::transform`]), and gemms on gpu0. The port of the
//! density-fitted overload of `cpp-final:src/integrals/active_space`
//! (`casscf_integrals`), its quantities in its layouts.

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::triangle_len;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, LockId, ManagerId, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, OP_N, OP_T, Part, PartMut, Ring, blas_extent, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;

use super::layout::Regions;
use super::{Density, EriDims, EriManager, GPU0, JkSum};
use crate::df_eri::PassSize;
use crate::stride;

/// Holds what [`EriManager::active_space`] leaves on gpu0 beside E_core.
///
/// Each is column-major and in the layouts of
/// `cpp-final:src/integrals/active_space`. `n_act` is the active orbitals'
/// count and `n_mo` all of C's columns; an active index `u` counts from 0,
/// C's column `n_core + u`.
pub struct ActiveSpaceInto<'a> {
    /// `h_eff = C_actᵀ (h + G) C_act`, `n_act × n_act`, with
    /// `G = 2 J[P] − K[P]` of the core density `P = C_core C_coreᵀ`.
    pub h_eff: PartMut<'a, f64>,
    /// `(tu|vw)` in chemists' notation, all `n_act⁴` elements, `(t, u, v,
    /// w)` at `t + n_act (u + n_act (v + n_act w))`.
    pub eri: PartMut<'a, f64>,
    /// ppaa, `(pq|uv)`: one `n_mo × n_mo` block in `(p, q)` an active pair
    /// `(u, v)`, element `(p, q, u, v)` at
    /// `p + n_mo (q + n_mo (u + n_act v))`. Symmetric in `p, q` and in
    /// `u, v`.
    pub ppaa: PartMut<'a, f64>,
    /// papa, `(pu|qv)`, in ppaa's layout: element `(p, q)` of block
    /// `(u, v)` is `Σ_Q L_Q,up L_Q,vq`, `L_Q,up = (C_actᵀ B_Q C)_up`; block
    /// `(v, u)` is block `(u, v)` transposed.
    pub papa: PartMut<'a, f64>,
}

/// Holds the scratch of [`EriManager::active_space`] on gpu0, in doubles.
///
/// It is the core's G, then F = h + G and `2h + G`, one gemm's intermediate
/// (`n_ao × n_mo`), E_core's sum, each active pair's density and its J, the
/// half-transform L uploaded from the host, and its active columns side by
/// side, γ. Laid out as tenants of the caller's step scratch, `T =
/// Span<f64>`, by [`EriManager::active_space_scratch`] in its `mem_budget`,
/// and carved once a body into `T = DeviceScratch<f64>`
/// ([`ActiveSpaceScratch::carve`]), which every call of the body reuses.
pub struct ActiveSpaceScratch<T> {
    /// `(n_ao, n_aux, n_mo, n_act)`, the call's it was laid out for.
    shape: (usize, usize, usize, usize),
    g: T,
    f: T,
    t: T,
    e: T,
    d: Vec<T>,
    j: Vec<T>,
    l: T,
    gamma: T,
}

impl ActiveSpaceScratch<Span<f64>> {
    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> ActiveSpaceScratch<DeviceScratch<'a, f64>> {
        let dev = |span| scratch.device(GPU0, span);
        ActiveSpaceScratch {
            shape: self.shape,
            g: dev(self.g),
            f: dev(self.f),
            t: dev(self.t),
            e: dev(self.e),
            d: self.d.into_iter().map(dev).collect(),
            j: self.j.into_iter().map(dev).collect(),
            l: dev(self.l),
            gamma: dev(self.gamma),
        }
    }
}

/// The active pairs `(u, v)`, `u <= v`, in the order of the pair pass's
/// densities: `v` outer.
fn pairs(n_act: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n_act).flat_map(|v| (0..=v).map(move |u| (u, v)))
}

impl EriManager {
    /// The `(device, pinned)` bytes of the manager's buffers
    /// [`Self::active_space`] takes at `(n_mo, n_act)` orbitals and a
    /// ring of `ring`: its pass of the active pairs' densities, one sum
    /// each ([`Self::jk_least`]), which holds the core's pass, and its
    /// transform of B into the active orbitals against all
    /// ([`Self::transform_least`]). What a plan that calls it hands
    /// [`Self::new`] as its `least`.
    #[must_use]
    pub fn active_space_least(
        dims: &EriDims,
        (n_mo, n_act): (usize, usize),
        ring: usize,
    ) -> (usize, usize) {
        let pass = Self::jk_least(dims, (None, 1), PassSize::new(triangle_len(n_act), ring));
        let transform = Self::transform_least(dims, (n_act, n_mo));
        (pass.0.max(transform.0), pass.1.max(transform.1))
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under
    /// [`Self::active_space_least`]'s device bytes: the plan's question,
    /// as [`Self::transform_fits`] is the transform's. With the key unset
    /// nothing is refused.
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
    /// // Oxygen's 2s and 2p active against its fourteen orbitals.
    /// let least = EriManager::active_space_least(&dims, (14, 4), 2).0 as u64;
    /// assert!(EriManager::active_space_fits(&dims, (14, 4), 2, Some(least)).is_ok());
    /// assert!(EriManager::active_space_fits(&dims, (14, 4), 2, Some(least - 1)).is_err());
    /// assert!(EriManager::active_space_fits(&dims, (14, 4), 2, None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the call takes of the ERI buffer.
    pub fn active_space_fits(
        dims: &EriDims,
        (n_mo, n_act): (usize, usize),
        ring: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::active_space_least(dims, (n_mo, n_act), ring).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the active-space integrals of {n_act} active \
                 orbitals of {n_mo} take {least} bytes of the ERI buffer; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// [`Self::active_space`]'s scratch at `(n_mo, n_act)` orbitals, the
    /// next tenants of `device`, the caller's step scratch on gpu0, which
    /// its `mem_budget` declares and its body carves
    /// ([`ActiveSpaceScratch::carve`]). Past its outputs' own size, about
    /// one ppaa (the pairs' densities and their J) and the half-transform
    /// L twice, `n_aux n_act n_mo` doubles.
    ///
    /// ```
    /// use fb_core_gpu::budget::Layout;
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let mut device = Layout::new();
    /// let _scratch = EriManager::active_space_scratch(&mut device, &dims, (14, 4));
    /// // Ten pairs' densities and their J are twenty n_ao² of the bytes.
    /// assert!(device.bytes() > 20 * 14 * 14 * size_of::<f64>());
    /// ```
    #[must_use]
    pub fn active_space_scratch(
        device: &mut Layout,
        dims: &EriDims,
        (n_mo, n_act): (usize, usize),
    ) -> ActiveSpaceScratch<Span<f64>> {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let n_pairs = triangle_len(n_act);
        ActiveSpaceScratch {
            shape: (n, q, n_mo, n_act),
            g: device.span(n * n),
            f: device.span(n * n),
            t: device.span(n * n_mo),
            e: device.span(1),
            d: (0..n_pairs).map(|_| device.span(n * n)).collect(),
            j: (0..n_pairs).map(|_| device.span(n * n)).collect(),
            l: device.span(q * n_act * n_mo),
            gamma: device.span(q * n_act * n_act),
        }
    }

    /// The active-space integrals of the orbitals `c` over the fitted B,
    /// `(mn|ls) ≈ Σ_Q B_Q,mn B_Q,ls`: E_core, returned, nuclear repulsion
    /// `e_nuc` included, and `into`'s h_eff, (tu|vw), ppaa and papa on
    /// gpu0 ([`ActiveSpaceInto`]). C's columns `[0, n_core)` are the
    /// doubly occupied core, `[n_core, n_core + n_act)` the active space,
    /// and the rest to `n_mo` the virtuals: `c` is `n_ao × n_mo`
    /// column-major on gpu0, and `h`, the core Hamiltonian, `n_ao × n_ao`.
    /// It takes no lock: the GPU guards and the manager's come in `held`,
    /// as for [`Self::build_jk`]; `dims` and `basis` are the ones the
    /// manager was made and built for. `scratch` is the caller's tenants
    /// on gpu0, laid out by [`Self::active_space_scratch`] at the call's
    /// orbitals, and `slab` its host slab of the half-transform, `n_aux ×
    /// n_act × n_mo`; it keeps nothing in either.
    ///
    /// | Quantity | From |
    /// |---|---|
    /// | `G = 2 J[P] − K[P]` | one J/K call of the core's factor ([`Density::Occupied`], `D = 2P`, at `J − K/2`); none for `n_core = 0` |
    /// | `E_core = E_nuc + 2 tr(P h) + tr(P G)` | `Σ_mi (C_core)_mi ((2h + G) C_core)_mi`, a gemm and a gemv, read on the host |
    /// | h_eff | `C_actᵀ (h + G) C_act`, two gemms |
    /// | ppaa | one J/K call of every pair's density `D_uv = (C_u C_vᵀ + C_v C_uᵀ) / 2`, `u <= v`, J alone; `Cᵀ J[D_uv] C` into blocks `(u, v)` and `(v, u)`, two gemms a pair |
    /// | `L_Q,up = (C_actᵀ B_Q C)_up` | the orbital-block transform into the host's `slab`, uploaded to gpu0 |
    /// | papa | block `(u, v)` `L_uᵀ L_v`, one strided-batched gemm over `u` a `v` |
    /// | (tu\|vw) | `γᵀ γ`, one gemm over `γ_Q,(u, t) = L_Q,t,n_core+u`, L's active columns |
    ///
    /// ppaa's J is the pair density's symmetric part, the whole of
    /// `J[C_u C_vᵀ]`, since an antisymmetric density's is zero. (tu|vw)
    /// is ppaa's active block to rounding, and papa's read as `(pu|qv)` at
    /// `p = t`, `q = v`: each element is
    /// `Σ_Q (C_tᵀ B_Q C_u)(C_vᵀ B_Q C_w)`, and γ's product leaves `(u, t)`
    /// against `(w, v)`, which is `(tu|vw)` read as `(ut|wv)`.
    ///
    /// **On any number of GPUs** each quantity is a pass's, so it is the
    /// same to the rounding of the passes' sums across the GPUs
    /// ([`Self::build_jk`], [`Self::transform`]). E_core comes down on
    /// gpu0's first ring stream, forked from its stream behind the gemv,
    /// and L goes up the same way through gpu0's pinned staging, a part
    /// at a time, each a ring wait on that copy alone. The call joins the
    /// ring stream back into gpu0's before it returns.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; a pass's or the
    /// transform's `Unsupported` when the manager was not made at
    /// [`Self::active_space_least`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(dims.n_aux.checked_mul(n_mo).and_then(|x| x.checked_mul(n_act))),
        "n_ao² and n_aux n_mo n_act are 32-bit extents"
    )]
    #[requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
        "h is n_ao × n_ao and C n_ao × n_mo"
    )]
    #[requires(
        eq!(into.h_eff.len(), n_act * n_act)
            && eq!(into.eri.len(), n_act * n_act * n_act * n_act)
            && eq!(into.ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(into.papa.len(), n_mo * n_mo * n_act * n_act),
        "the outputs are n_act², n_act⁴ and twice n_mo² n_act²"
    )]
    #[requires(
        eq!(scratch.shape, (dims.n_ao, dims.n_aux, n_mo, n_act)),
        "the scratch was laid out for this call's extents, which its tenants hold"
    )]
    #[requires(
        eq!(slab.len(), dims.n_aux * n_act * n_mo),
        "the slab is n_aux × n_act × n_mo"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::active_space_least(dims, (n_mo, n_act), self.depth).0, self.least.0)
            && le!(Self::active_space_least(dims, (n_mo, n_act), self.depth).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn active_space(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        e_nuc: f64,
        (scratch, slab): (&mut ActiveSpaceScratch<DeviceScratch<'_, f64>>, &mut [f64]),
        into: &mut ActiveSpaceInto<'_>,
    ) -> Result<f64> {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let a = n_act;
        // The extents the BLAS takes, each within the contracts' i32.
        let x = Extents {
            n,
            q,
            n_mo,
            a,
            n_core,
            ni: blas_extent("n", n)?,
            mi: blas_extent("n_mo", n_mo)?,
            ai: blas_extent("a", a)?,
            ci: blas_extent("n_core", n_core)?,
            qi: blas_extent("q", q)?,
        };
        let call = Call {
            dims,
            basis,
            h,
            core: part(&c, 0, n * n_core),
            act: part(&c, n * n_core, n * a),
            all: part(&c, 0, n * n_mo),
        };
        self.core_fock(&call, &x, held, scratch, into)?;
        self.ppaa(&call, &x, held, scratch, into)?;
        let ActiveSpaceScratch { e, l, gamma, .. } = scratch;

        // L, the active orbitals against all, through the host.
        self.transform(
            dims,
            basis,
            held,
            (call.act, a),
            (call.all, n_mo),
            (None, slab),
        )?;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let gpu = held.gpu(GPU0);
        let st = &mut state[GPU0];
        let ring = &st.ring[0];
        // The upload overwrites L, which the last call's gemms read.
        let chunk = (st.pinned.len() / size_of::<f64>()).min(slab.len());
        let mut p = Regions::default();
        let staged = p.add::<f64>(chunk);
        let h_l = st.pinned.tenant(&p.span::<f64>(staged, chunk));
        let up = Ring::upload_chunked(gpu.stream(), ring, h_l, slab, &mut *l, true)?;
        let host = up.home()?;

        papa(gpu, &x, &*l, &mut into.papa)?;
        active_eri(gpu, &x, &*l, &mut *gamma, &mut into.eri)?;

        if n_core == 0 {
            return Ok(e_nuc);
        }
        // E_core's sum down behind the gemv, on the ring stream.
        let h_e = Ring::download(gpu.stream(), ring, host, &*e)?.home()?;
        Ok(e_nuc + h_e[0])
    }

    /// G of the core, `F = h + G`, `h_eff = C_actᵀ F C_act` and E_core's
    /// sum, left on gpu0 in the scratch's `e`.
    fn core_fock(
        &self,
        call: &Call<'_>,
        x: &Extents,
        held: &mut Held<'_>,
        scratch: &mut ActiveSpaceScratch<DeviceScratch<'_, f64>>,
        into: &mut ActiveSpaceInto<'_>,
    ) -> Status {
        let Call {
            dims,
            basis,
            h,
            core,
            act,
            ..
        } = *call;
        let Extents {
            n,
            a,
            n_core,
            ni,
            ci,
            ..
        } = *x;
        let ActiveSpaceScratch { g, f, t, e, .. } = scratch;
        // G of the core, F = h + G, and h_eff = C_actᵀ F C_act.
        if n_core > 0 {
            self.build_jk(
                dims,
                basis,
                held,
                (&[Density::Occupied(core, n_core)], false),
                &mut [JkSum {
                    j: &[1.0],
                    k: &[-0.5],
                    into: part_mut(&mut *g, 0, n * n),
                }],
            )?;
        }
        let gpu = held.gpu(GPU0);
        if n_core > 0 {
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, &h, ni, 1.0, &*g, ni, &mut *f, ni)?;
        } else {
            gpu.stream().copy_device(&mut *f, &h)?;
        }
        fb_recipes::congruence(
            gpu,
            (a, n, n, a),
            (OP_T, &act),
            &*f,
            (OP_N, &act),
            (1.0, 0.0),
            &mut part_mut(&mut *t, 0, n * a),
            &mut into.h_eff,
        )?;
        // E_core's sum: g ← h + F = 2h + G, then Σ C_core ∘ (g C_core).
        if n_core > 0 {
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, &h, ni, 1.0, &*f, ni, &mut *g, ni)?;
            let mut gc = part_mut(&mut *t, 0, n * n_core);
            gpu.gemm(
                OP_N, OP_N, ni, ci, ni, 1.0, &*g, ni, &core, ni, 0.0, &mut gc, ni,
            )?;
            let ni_ci = blas_extent("n * n_core", n * n_core)?;
            gpu.gemv(
                OP_T,
                ni_ci,
                1,
                1.0,
                &core,
                ni_ci,
                &part(&*t, 0, n * n_core),
                0.0,
                &mut *e,
            )?;
        }
        Ok(())
    }

    /// ppaa: J of every pair's density in one pass, then `Cᵀ J C` into
    /// blocks `(u, v)` and `(v, u)`.
    fn ppaa(
        &self,
        call: &Call<'_>,
        x: &Extents,
        held: &mut Held<'_>,
        scratch: &mut ActiveSpaceScratch<DeviceScratch<'_, f64>>,
        into: &mut ActiveSpaceInto<'_>,
    ) -> Status {
        let Call {
            dims,
            basis,
            act,
            all,
            ..
        } = *call;
        let Extents { n, n_mo, a, ni, .. } = *x;
        let n2 = n * n;
        let ActiveSpaceScratch { t, d, j, .. } = scratch;
        let gpu = held.gpu(GPU0);
        for ((u, v), d) in pairs(a).zip(d.iter_mut()) {
            let (cu, cv) = (part(&act, n * u, n), part(&act, n * v, n));
            gpu.gemm(OP_N, OP_T, ni, ni, 1, 0.5, &cu, ni, &cv, ni, 0.0, d, ni)?;
            gpu.gemm(OP_N, OP_T, ni, ni, 1, 0.5, &cv, ni, &cu, ni, 1.0, d, ni)?;
        }
        let n_pairs = d.len();
        let unit: Vec<f64> = (0..2 * n_pairs - 1)
            .map(|i| f64::from(u8::from(i == n_pairs - 1)))
            .collect();
        let zeros: Vec<f64> = (0..n_pairs).map(|_| 0.0).collect();
        let densities: Vec<Density<'_>> =
            d.iter().map(|d| Density::Dense(part(d, 0, n2))).collect();
        // Sum k weighs density k's J alone: a window of the unit
        // vector, its one at k.
        let mut sums: Vec<JkSum<'_, '_>> = (j.iter_mut().enumerate())
            .map(|(k, j)| JkSum {
                j: &unit[n_pairs - 1 - k..][..n_pairs],
                k: &zeros,
                into: part_mut(j, 0, n2),
            })
            .collect();
        self.build_jk(dims, basis, held, (&densities, false), &mut sums)?;
        drop(sums);
        let gpu = held.gpu(GPU0);
        let block = n_mo * n_mo;
        for ((u, v), j) in pairs(a).zip(j.iter()) {
            let at = block * (u + a * v);
            fb_recipes::congruence(
                gpu,
                (n_mo, n, n, n_mo),
                (OP_T, &all),
                j,
                (OP_N, &all),
                (1.0, 0.0),
                &mut part_mut(&mut *t, 0, n * n_mo),
                &mut part_mut(&mut into.ppaa, at, block),
            )?;
            if u != v {
                // Block (v, u) is block (u, v), and lies before it.
                let (mut before, written) = split_at_mut(&mut into.ppaa, at);
                gpu.stream().copy_device(
                    &mut part_mut(&mut before, block * (v + a * u), block),
                    &part(&written, 0, block),
                )?;
            }
        }
        Ok(())
    }
}

/// The inputs of one [`EriManager::active_space`] call that its stages
/// read.
///
/// `core`, `act` and `all` are C's core, active and every column.
struct Call<'a> {
    dims: &'a EriDims,
    basis: &'a BasisSet,
    h: Part<'a, f64>,
    core: Part<'a, f64>,
    act: Part<'a, f64>,
    all: Part<'a, f64>,
}

/// A call's extents: `n` AOs, `q` aux functions, `n_mo` orbitals, `a`
/// active and `n_core` core.
///
/// `ni`, `mi`, `ai`, `ci` and `qi` are `n`, `n_mo`, `a`, `n_core` and `q`
/// as the BLAS takes them.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    q: usize,
    n_mo: usize,
    a: usize,
    n_core: usize,
    ni: i32,
    mi: i32,
    ai: i32,
    ci: i32,
    qi: i32,
}

/// papa: block `(u, v) = L_uᵀ L_v`, `L_u` at `Q + n_aux (p + n_mo u)`.
fn papa(
    gpu: &GpuResources,
    x: &Extents,
    l: &DeviceScratch<'_, f64>,
    papa: &mut PartMut<'_, f64>,
) -> Status {
    let Extents {
        q,
        n_mo,
        a,
        mi,
        ai,
        qi,
        ..
    } = *x;
    let (block, lu) = (n_mo * n_mo, q * n_mo);
    for v in 0..a {
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            mi,
            mi,
            qi,
            1.0,
            l,
            qi,
            stride("lu", lu)?,
            &part(l, lu * v, lu),
            qi,
            0,
            0.0,
            &mut part_mut(papa, block * a * v, block * a),
            mi,
            stride("block", block)?,
            ai,
        )?;
    }
    Ok(())
}

/// (tu|vw): γ's column `(u, t)` is `L_t`'s column `n_core + u`, then
/// `γᵀ γ`.
fn active_eri(
    gpu: &GpuResources,
    x: &Extents,
    l: &DeviceScratch<'_, f64>,
    gamma: &mut DeviceScratch<'_, f64>,
    eri: &mut PartMut<'_, f64>,
) -> Status {
    let Extents {
        q,
        n_mo,
        a,
        n_core,
        qi,
        ..
    } = *x;
    let lu = q * n_mo;
    for tt in 0..a {
        gpu.stream().copy_device(
            &mut part_mut(gamma, q * a * tt, q * a),
            &part(l, lu * tt + q * n_core, q * a),
        )?;
    }
    let aa = blas_extent("a * a", a * a)?;
    gpu.gemm(
        OP_T, OP_N, aa, aa, qi, 1.0, &*gamma, qi, &*gamma, qi, 0.0, eri, aa,
    )?;
    Ok(())
}
