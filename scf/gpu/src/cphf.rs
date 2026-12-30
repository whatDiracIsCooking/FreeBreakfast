//! The CPHF's system on gpu0, `M U = B` for a block of occupied-virtual
//! columns (`docs/hessian.md`, "The solver"): the operator M
//! ([`OrbitalHessian`]'s product, the orbital-energy diagonal plus
//! one `build_jk` over the columns' `Density::Shared` densities carried
//! back to the MO basis, or a [`Product`] from the MO store or the
//! explicit orbital Hessian), its preconditioner `(ε_a − ε_i)⁻¹` and the
//! lockstep solver ([`Pcg`]) as one type, RHF's model of
//! [`LinearOperator`](fb_recipes::LinearOperator), for every step of
//! `fb-steps` that solves it: `hessian_response` with a batch of nuclear
//! coordinates' right-hand sides, and a Z-vector equation with its one.
//!
//! **Its scratch is the caller's step scratch**, laid out by [`Cphf::new`]
//! in `mem_budget` and again in the body, as [`Pcg::new`] lays out the
//! solver's, which it holds: on gpu0, for blocks of at most `k` columns,
//! the product's left factors `2 C_v U` and its half-transformed `G C_o`,
//! `n_ao n_occ k` each, a J/K call's `k` sums of `n_ao²` (one, for a
//! system whose products make no pass: [`Cphf::for_store`]), and the
//! diagonal, `ε_a − ε_i` then its floored inverse, `n_vir n_occ` each, with its
//! pinned host end; then the solver's. the body carves them once
//! ([`Cphf::carve`], which also uploads the diagonal) and the [`System`]
//! it gets solves block after block in them. Between solves the left
//! factors, the half-transformed block and the sums are the caller's to
//! lend to other work ([`System::left`], [`System::half`],
//! [`System::sums`]).
//!
//! The J/K weights are the caller's, `2 k²` doubles filled by
//! [`OrbitalHessian::weights`]: a host tenant of its `Output`, or at one
//! column a `[f64; 2]`.
//!
//! **The inner-outer solve** ([`System::solve_inner_outer`] over
//! [`Cphf::flexible`]'s layout; `docs/hessian.md`, "The solver", "The kept
//! exchange") is the MO store's path with a preconditioner that is itself a
//! solve: [`Solver::solve_flexible`]'s outer recurrence on the store's
//! exact fp64 product, its inner lockstep solve on the kept exchange
//! ([`EriManager::kept_exchange_product`]) in fp32, over blocks and a
//! localization the caller built.

use contracts::{debug_requires, requires};
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager, KeptExchange};
use fb_recipes::pcg::{FlexibleCounts, Pcg, Solver};

use crate::{GPU0, OrbitalHessian, gaps};

/// The inner solve's stop in [`System::solve_inner_outer`], a fraction of
/// each column's outer residual norm: the inner-outer prototype's
/// (`experimental/optimize_nuclear_hessian/README.md`, "Inner-outer"),
/// where 17 inner sweeps over three outer ones reached 1e-6 on gly5.
const INNER_STOP: f64 = 1e-2;

/// The CPHF's tenants of the caller's scratch on gpu0, for blocks of at
/// most `k` columns at `n` AOs and `o` occupied orbitals: the one layout
/// `mem_budget` declares and the body carves.
pub struct Cphf {
    n: usize,
    o: usize,
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    diagonal: Span<f64>,
    h_diagonal: Span<f64>,
    pcg: Pcg,
}

/// The CPHF's tenants carved from a lease for one body ([`Cphf::carve`]),
/// the diagonal on the device: it solves block after block in them.
pub struct System<'a> {
    n: usize,
    o: usize,
    /// A product's left factors `2 C_v U`, `n_ao × n_occ k`: the caller's
    /// between solves.
    pub left: DeviceScratch<'a, f64>,
    /// A product's `G C_o`, `n_ao × n_occ k`: the caller's between solves.
    pub half: DeviceScratch<'a, f64>,
    /// A J/K call's `k` sums, `n_ao²` each, or [`Cphf::for_store`]'s one:
    /// the caller's between solves.
    pub sums: Vec<DeviceScratch<'a, f64>>,
    /// `ε_a − ε_i` at `a + n_vir i`, then its floored inverse, the
    /// preconditioner.
    diagonal: DeviceScratch<'a, f64>,
    solver: Solver<'a>,
    /// [`System::products`].
    products: usize,
}

/// Where each product of [`System::solve_with`] comes from.
#[derive(Clone, Copy)]
pub enum Product<'a> {
    /// One [`EriManager::build_jk`] over the columns' densities.
    Fitted,
    /// A pass over the explicit orbital Hessian's triangle
    /// ([`EriManager::orbital_hessian`]).
    Triangle(&'a [f64]),
    /// The MO store's blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`
    /// ([`EriManager::mo_store`]).
    MoStore((&'a [f64], &'a [f64], &'a [f64])),
}

/// A closed shell's extents.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    /// The AOs, and the orbitals.
    pub n: usize,
    /// The occupied orbitals, C's first columns.
    pub o: usize,
}

/// The fit a product's J/K call reads.
#[derive(Clone, Copy)]
pub struct Fit<'a> {
    /// The fit's manager.
    pub manager: &'a EriManager,
    /// The ERI's dimensions.
    pub dims: &'a EriDims,
    /// The orbital basis.
    pub basis: &'a BasisSet,
}

/// The orbitals a product reads, on gpu0, and its J/K weights.
#[derive(Clone, Copy)]
pub struct Orbitals<'a> {
    /// C's first `n_occ` columns.
    pub c_o: Part<'a, f64>,
    /// C's last `n_vir` columns.
    pub c_v: Part<'a, f64>,
    /// The J/K weights of a pass of `k` densities
    /// ([`OrbitalHessian::weights`], `2 k²`).
    pub weights: &'a [f64],
}

/// A solve's columns, each `n_vir n_occ` long with `U_ai` at `a + n_vir i`
/// and one after another.
pub struct Columns<'a, B, X> {
    /// The right-hand sides.
    pub b: &'a B,
    /// U, solved from zero.
    pub x: &'a mut X,
    /// The true residuals `‖M x − b‖`, one a column.
    pub residuals: &'a mut [f64],
}

/// A solve's stop, and the step its errors name.
#[derive(Clone, Copy, Debug)]
pub struct Stop<'a> {
    /// The step.
    pub step: &'a str,
    /// The absolute bound on each column's recurrence residual norm.
    pub tolerance: f64,
    /// The most sweeps.
    pub max_iterations: usize,
    /// Whether the early sweeps' products are fp32 (the run keeps B's fp32
    /// copy, `[eri] fp32_copy`).
    pub fp32: bool,
}

/// Both operators' data of [`System::solve_inner_outer`].
#[derive(Clone, Copy)]
pub struct Operators<'a> {
    /// The MO store's blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`, as
    /// [`Product::MoStore`] holds them: the exact operator's.
    pub store: (&'a [f64], &'a [f64], &'a [f64]),
    /// The kept pairs, the inner operator's.
    pub kept: &'a KeptExchange,
    /// Each GPU's blocks of the kept exchange
    /// ([`EriManager::kept_exchange_blocks`]).
    pub blocks: &'a [Part<'a, f32>],
}

/// The widths [`Cphf::layout`] sizes its tenants at.
struct Widths {
    /// The columns of the left factors and of the half-transformed block.
    k: usize,
    /// The sums of a J/K call.
    sums: usize,
    /// The solver's columns.
    block: usize,
}

impl Cphf {
    /// The system's tenants, after what `device` and `pinned` already
    /// hold: with `n_vir = n − o`, `2 n o k + k n² + 2 n_vir o` doubles of
    /// gpu0's device scratch and `2 n_vir o` of its pinned, then
    /// [`Pcg::new`]'s at order `n_vir o` and `k` columns.
    #[requires(
        fits_i32!(dims.n.checked_mul(dims.n))
            && fits_i32!(dims.n.checked_mul(dims.o).and_then(|no| no.checked_mul(k))),
        "a sum, and a block of k columns' left factors, fit a 32-bit index"
    )]
    #[debug_requires(
        le!(1, dims.o) && le!(dims.o + 1, dims.n) && le!(1, k),
        "an occupied and a virtual orbital, and a column"
    )]
    pub fn new(device: &mut Layout, pinned: &mut Layout, dims: Dims, k: usize) -> Self {
        Self::layout(
            device,
            pinned,
            dims.n,
            dims.o,
            Widths {
                k,
                sums: k,
                block: k,
            },
        )
    }

    /// [`Cphf::new`]'s tenants for a system whose products make no J/K
    /// call ([`Product::MoStore`], [`Product::Triangle`]): one sum of
    /// `n²` in place of `k`, which the caller borrows ([`System::sums`]),
    /// the left factors and the half-transformed block for `k` columns,
    /// which the caller lends to other work, and the solver for blocks of
    /// at most `block` columns, so `2 n o k + n² + 2 n_vir o` doubles of
    /// gpu0's device scratch then [`Pcg::new`]'s at `block` columns
    /// (`docs/measured/hessian.md`, "The atom batch's width";
    /// `docs/hessian.md`, "The CPHF's column block"). Its system takes no
    /// [`Product::Fitted`] of more than one column, and no
    /// [`System::two_electron`] of more than one density.
    #[requires(
        fits_i32!(dims.n.checked_mul(dims.n))
            && fits_i32!(dims.n.checked_mul(dims.o).and_then(|no| no.checked_mul(k))),
        "a sum, and a block of k columns' left factors, fit a 32-bit index"
    )]
    #[debug_requires(
        le!(1, dims.o) && le!(dims.o + 1, dims.n) && le!(1, k) && le!(1, block),
        "an occupied and a virtual orbital, and a column"
    )]
    pub fn for_store(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: Dims,
        k: usize,
        block: usize,
    ) -> Self {
        let (sums, Dims { n, o }) = (1, dims);
        Self::layout(device, pinned, n, o, Widths { k, sums, block })
    }

    /// These tenants and [`Pcg::flexible`]'s, for
    /// [`System::solve_inner_outer`], after what `device` already holds:
    /// `5 n_vir n_occ block` doubles more of gpu0's device scratch, `block`
    /// the solver's columns, and no pinned. Made from [`Cphf::for_store`]'s
    /// layout, whose system makes no J/K call.
    #[must_use]
    pub fn flexible(mut self, device: &mut Layout) -> Self {
        self.pcg = self.pcg.flexible(device);
        self
    }

    /// The tenants at `n` AOs, `o` of them occupied, and the widths `w`, in
    /// [`Cphf::new`]'s order; its contracts are the callers'.
    fn layout(device: &mut Layout, pinned: &mut Layout, n: usize, o: usize, w: Widths) -> Self {
        let Widths { k, sums, block } = w;
        let vo = (n - o) * o;
        Self {
            n,
            o,
            left: device.span(n * o * k),
            half: device.span(n * o * k),
            sums: (0..sums).map(|_| device.span(n * n)).collect(),
            diagonal: device.span(2 * vo),
            h_diagonal: pinned.span(2 * vo),
            pcg: Pcg::new(device, pinned, vo, block),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body, and
    /// the diagonal of the orbital energies `eps`, `n` of them ascending,
    /// uploaded on `gpu`'s stream: `ε_a − ε_i` at `a + n_vir i`, and the
    /// preconditioner, its floored inverse ([`gaps`]). The upload's `Pending` is
    /// dropped: nothing rewrites its host end, which stays carved to the
    /// step-end sync.
    ///
    /// # Errors
    /// The upload's enqueue's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(le!(self.n, eps.len()), "an energy an orbital")]
    pub fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        gpu: &GpuResources,
        eps: &[f64],
    ) -> Result<System<'a>> {
        let (n, o) = (self.n, self.o);
        let v = n - o;
        let mut diagonal = scratch.device(GPU0, self.diagonal);
        let mut host: PinnedScratch<'a, f64> = scratch.pinned(GPU0, self.h_diagonal);
        gaps(&eps[..n], o, host.split_at_mut(v * o));
        drop(gpu.stream().upload(&mut diagonal, host)?);
        Ok(System {
            n,
            o,
            left: scratch.device(GPU0, self.left),
            half: scratch.device(GPU0, self.half),
            sums: (self.sums.into_iter())
                .map(|s| scratch.device(GPU0, s))
                .collect(),
            diagonal,
            solver: self.pcg.carve(scratch),
            products: 0,
        })
    }
}

impl System<'_> {
    /// U from zero for `columns`, at most the layout's `k`: `M U = B` by
    /// [`Solver::solve`], whose page is the recurrence, its stop (`stop`'s
    /// tolerance within its sweeps), the true residuals it leaves and the
    /// sweeps and fp32 sweeps it returns. Each sweep's product, and the
    /// true residuals', is [`OrbitalHessian::apply`] over one
    /// [`EriManager::build_jk`] of `fit` at `orbitals`, its fp32 pass
    /// asked in the solver's early sweeps when `stop.fp32` allows it; the
    /// preconditioner is the diagonal's inverse.
    ///
    /// The caller holds the manager's lock and every GPU's, as any reader
    /// of `build_jk`.
    ///
    /// # Errors
    /// [`Solver::solve`]'s, naming `stop.step`: `MaxIterationsExceeded`, and
    /// `Divergence` for a direction with `p·Mp ≤ 0`, an unstable
    /// reference; or the manager's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed ([`Solver::solve`]).
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        fit: Fit<'_>,
        orbitals: Orbitals<'_>,
        columns: Columns<'_, impl DeviceSlice<f64>, impl DeviceSliceMut<f64>>,
        stop: Stop<'_>,
    ) -> Result<(usize, usize)> {
        self.solve_with(held, fit, orbitals, columns, stop, Product::Fitted)
    }

    /// [`System::solve`], each product as `product` says: the fitted
    /// J/K call, a pass over the explicit orbital Hessian's triangle
    /// ([`EriManager::orbital_hessian_product`]), or the product from the
    /// MO store's blocks ([`EriManager::mo_rotation_product`]): the same
    /// M to the rounding, the last two with no J/K call. `stop`'s fp32
    /// sweeps are each product's fp32 form: the fitted pass's fp32 pass,
    /// or the triangle's or the store's product in fp32.
    ///
    /// # Errors
    /// [`System::solve`]'s.
    ///
    /// # Panics
    /// [`System::solve`]'s.
    pub fn solve_with(
        &mut self,
        held: &mut Held<'_>,
        fit: Fit<'_>,
        orbitals: Orbitals<'_>,
        columns: Columns<'_, impl DeviceSlice<f64>, impl DeviceSliceMut<f64>>,
        stop: Stop<'_>,
        product: Product<'_>,
    ) -> Result<(usize, usize)> {
        let Fit {
            manager,
            dims,
            basis,
        } = fit;
        let Orbitals { c_o, c_v, weights } = orbitals;
        let Columns { b, x, residuals } = columns;
        let (step, stop) = (stop.step, (stop.tolerance, stop.max_iterations, stop.fp32));
        let System {
            n,
            o,
            left,
            half,
            sums,
            diagonal,
            solver,
            products,
        } = self;
        let vo = (*n - *o) * *o;
        let hessian = OrbitalHessian::new((*n, *o), (c_o, c_v), part(&*diagonal, 0, vo), weights);
        let preconditioner = part(&*diagonal, vo, vo);
        solver.solve(
            held,
            step,
            (b, &preconditioner),
            x,
            stop,
            residuals,
            &mut |held: &mut Held<'_>,
                  columns: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  fp32: bool| {
                *products += 1;
                let gap = part(&*diagonal, 0, vo);
                match product {
                    Product::Fitted => {}
                    Product::Triangle(store) => {
                        return manager.orbital_hessian_product(
                            held,
                            (*o, *n - *o),
                            store,
                            &gap,
                            (input, columns.len(), fp32),
                            output,
                        );
                    }
                    Product::MoStore(blocks) => {
                        return manager.mo_rotation_product(
                            held,
                            (*o, *n - *o, dims.n_aux),
                            blocks,
                            &gap,
                            (input, columns.len(), fp32),
                            output,
                        );
                    }
                }
                hessian.with_fp32(fp32).apply(
                    held,
                    &mut |held, d, into| manager.build_jk(dims, basis, held, d, into),
                    (left, half, sums),
                    (input, columns.len()),
                    output,
                )
            },
        )
    }

    /// The products M's every solve of the system has taken since it was
    /// carved, the true residuals' among them: each one pass over the
    /// fitted tensor, the MO store's blocks or the explicit orbital
    /// Hessian's triangle, as its [`Product`] says; of an inner-outer
    /// solve the exact products alone, its inner ones counted in its
    /// [`FlexibleCounts`]. Over the triangle a
    /// product streams it once for each run of columns the ERI buffer
    /// holds ([`EriManager::orbital_hessian_product`]), once where it
    /// holds the block's.
    #[must_use]
    pub fn products(&self) -> usize {
        self.products
    }

    /// U from zero for `columns`, as [`System::solve`], by the inner-outer
    /// recurrence (the module's "The inner-outer solve"):
    /// [`Solver::solve_flexible`] with the exact operator the MO store's
    /// product, [`EriManager::mo_rotation_product`] over `operators.store`
    /// at `fit`'s aux functions, every one fp64, and the inner
    /// [`EriManager::kept_exchange_product`] over the caller's kept pairs
    /// and each GPU's blocks, which the caller built by
    /// [`EriManager::kept_exchange_blocks`] from the same store and its
    /// localization, its two-electron part `f32` (the inner's products are
    /// counted as fp32). Both levels take the diagonal's floored inverse;
    /// the inner solves each column to 1e-2 of its outer residual's norm
    /// (the inner-outer prototype's), at most `stop.max_iterations` sweeps
    /// a call, and the outer to `stop.tolerance`, within as many sweeps;
    /// `stop.fp32` and `fit`'s basis are not read. The true residuals by
    /// the exact product land in `columns.residuals`, and both levels'
    /// sweeps and product-columns by precision are returned. The system
    /// needs [`Cphf::flexible`]'s layout; the caller holds the manager's
    /// lock and every GPU's.
    ///
    /// # Errors
    /// [`Solver::solve_flexible`]'s, naming `stop.step`: `MaxIterationsExceeded`
    /// of either level, and `Divergence` for a direction with `p·Mp ≤ 0`;
    /// or the manager's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed ([`Solver::solve_flexible`]), or
    /// the layout was not [`Cphf::flexible`]'s.
    pub fn solve_inner_outer(
        &mut self,
        held: &mut Held<'_>,
        fit: Fit<'_>,
        operators: Operators<'_>,
        columns: Columns<'_, impl DeviceSlice<f64>, impl DeviceSliceMut<f64>>,
        stop: Stop<'_>,
    ) -> Result<FlexibleCounts> {
        let (manager, n_aux) = (fit.manager, fit.dims.n_aux);
        let Operators {
            store,
            kept,
            blocks,
        } = operators;
        let Columns { b, x, residuals } = columns;
        let (step, tolerance, max_iterations) = (stop.step, stop.tolerance, stop.max_iterations);
        let System {
            n,
            o,
            diagonal,
            solver,
            products,
            ..
        } = self;
        let (o, v) = (*o, *n - *o);
        let vo = v * o;
        let gap = part(&*diagonal, 0, vo);
        let preconditioner = part(&*diagonal, vo, vo);
        let mut exact = |held: &mut Held<'_>,
                         columns: &[usize],
                         input: &Part<'_, f64>,
                         output: &mut PartMut<'_, f64>,
                         _: bool| {
            *products += 1;
            let m = columns.len();
            manager.mo_rotation_product(held, (o, v, n_aux), store, &gap, (input, m, false), output)
        };
        let mut inner = |held: &mut Held<'_>,
                         columns: &[usize],
                         input: &Part<'_, f64>,
                         output: &mut PartMut<'_, f64>,
                         _: bool| {
            let m = columns.len();
            manager.kept_exchange_product(
                held,
                (o, v, n_aux),
                (kept, blocks),
                &gap,
                (input, m),
                output,
            )
        };
        solver.solve_flexible(
            held,
            step,
            (b, &preconditioner),
            x,
            (tolerance, max_iterations),
            (INNER_STOP, max_iterations, true),
            residuals,
            (&mut exact, &mut inner),
        )
    }

    /// `M U − B` of the last [`System::solve`]'s first `columns` columns,
    /// `n_vir n_occ` each, side by side: the vectors whose norms are its
    /// true residuals ([`Solver::residual`]), held until the next solve.
    pub fn residual(&self, columns: usize) -> Part<'_, f64> {
        self.solver.residual(columns)
    }

    /// `G = J − ½ K` of the first `m` densities `L_c C_oᵀ + C_o L_cᵀ`,
    /// `L_c` the `n_ao × n_occ` blocks the caller wrote into
    /// [`System::left`], into the first `m` of [`System::sums`]: the
    /// product's two-electron part alone
    /// ([`OrbitalHessian::two_electron`]), one [`EriManager::build_jk`],
    /// for another left factor's G against C_o (the Hessian's
    /// `C_o S^x_oo`). The arguments are [`System::solve`]'s.
    ///
    /// # Errors
    /// The manager's failure.
    pub fn two_electron(
        &mut self,
        held: &mut Held<'_>,
        fit: Fit<'_>,
        orbitals: Orbitals<'_>,
        m: usize,
    ) -> Status {
        let Fit {
            manager,
            dims,
            basis,
        } = fit;
        let Orbitals { c_o, c_v, weights } = orbitals;
        let vo = (self.n - self.o) * self.o;
        let gap = part(&self.diagonal, 0, vo);
        OrbitalHessian::new((self.n, self.o), (c_o, c_v), gap, weights).two_electron(
            held,
            &mut |held, d, into| manager.build_jk(dims, basis, held, d, into),
            (&self.left, m),
            &mut self.sums,
        )
    }
}
