//! A state average's root in `casscf_hessian_response`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"): past the CP
//! columns Λ, its four response terms by name
//! (`fb_mcscf::hessian_response::RESPONSE_TERMS`),
//!
//! ```text
//! L_xλ Λ        = (G_I^x + I^x z) · λ^y          sa_terms::Tenants::lxl
//! Λᵀ ∇²E_I Λ    = λ^x · H_I λ^y                  RelaxedHessian::apply_coupled at e_I
//! Λᵀ T(·, Λ, z) = λ^x · T(·, λ^y, z)             ThirdDerivative::apply
//! ΔH_I          = 2 Σ_s ℋ^x_Is ℋ^y_Is / (E_I − E_s)  root_rotation::Tenants::run
//! ```
//!
//! the last over the pairs of equal weights holding root I
//! (`docs/casscf_hessian.md`, "Root rotations"), zero when none is;
//! the operator at `casscf_response`'s z built once for both of its
//! uses; root I's own parameter Hessian has its CI rows times `2 w_r` and
//! its Θ rows times `2 (w_r − w_s)` at the one-hot weights, the rows'
//! scale [`RelaxedHessian::apply_coupled`] leaves out. And its field
//! block ([`Sa::split`], [`Sa::rotation_field`]), the five terms at y =
//! F_c ([`FIELD_TERMS`]), three read out of the terms over every column,
//! summed into the field block (`docs/casscf_hessian.md`, "The dipole
//! derivative"). The tenants' layouts are [`ColumnBlockSpans::new`] and
//! [`SaSpans::new`].

use fb_basis::BasisSet;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::pool::HostPool;

use super::GPU0;
use super::field::{Field, FieldAt, FieldSpans};
use crate::derivative::{self, Point};
use crate::hessian_response::{Columns, DIPOLE};
use crate::relaxed_hessian::RelaxedHessian;
use crate::root_rotation;
use crate::sa_terms::{self, Rhs};
use crate::third_derivative::{self, Rotations, ThirdDerivative};
use crate::zvector::rotating_pairs;

/// A state average's field terms by name, in the order
/// `casscf_hessian_response`'s field terms hold them.
pub const FIELD_TERMS: [&str; 5] = [
    "lxlambda_lambda",
    "lambda_lxf",
    "root_hessian",
    "third",
    "rotation",
];

/// Holds the layout of the tenants of a state average's root past
/// `casscf_hessian_response`'s own (`docs/casscf_hessian.md`, "The
/// state-averaged Hessian").
///
/// In order: the derivative integrals' walk ([`derivative::Spans`]), the
/// operator at z ([`third_derivative::Spans`]) and L_xλ's
/// ([`sa_terms::Spans`]), the walk in L_xλ's runs, the one walk it makes,
/// at most the derivative's atoms, and the eliminated pairs'
/// ([`root_rotation::Spans`]); on gpu0 M¹ and z; pinned, M¹'s, S^x's, h^x's
/// and V^x's host ends (every coordinate), z_o's and z_c's reads, z in the
/// operator's layout and L_xλ, a column a coordinate, and the eliminated
/// pairs' ℋ (`nroots²` a column, the field's three past the coordinates')
/// and θ^x (`nroots²` a coordinate) and every root's term (`(3 n_atom)²` a
/// root, after it the field's `3 n_atom × 3` in its room); h^F's and the
/// field's terms': L_λF, three columns of the operator's layout, and the
/// field's terms' host ends past the coordinates', λ^x · ∇²E_I λ^y, `n_x²`,
/// then L_xλ λ^y and λ^x · T(·, λ^y, z), `3 n_atom × n_x` each. The block
/// of columns its products go through is beside it ([`ColumnBlockSpans`]).
pub struct SaSpans {
    walk: derivative::Spans,
    op: third_derivative::Spans,
    terms: sa_terms::Spans,
    rotation: root_rotation::Spans,
    m1: Span<f64>,
    z: Span<f64>,
    h_m1: Span<f64>,
    h_sx: Span<f64>,
    h_hx: Span<f64>,
    h_vx: Span<f64>,
    h_z_o: Span<f64>,
    h_z_c: Span<f64>,
    h_z: Span<f64>,
    h_lxl: Span<f64>,
    h_coupling: Span<f64>,
    h_theta: Span<f64>,
    h_term: Span<f64>,
    field: FieldSpans,
    h_lxf: Span<f64>,
    h_squares: Span<f64>,
}

/// [`SaSpans`] carved, each host end home until its read.
pub struct Sa<'a> {
    walk: derivative::Tenants<'a>,
    op: third_derivative::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    /// The eliminated pairs' tenants, the cubic's block among their calls.
    pub(crate) rotation: root_rotation::Tenants<'a>,
    m1: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    h_m1: Option<PinnedScratch<'a, f64>>,
    h_sx: PinnedScratch<'a, f64>,
    h_hx: PinnedScratch<'a, f64>,
    h_vx: PinnedScratch<'a, f64>,
    h_z_o: Option<PinnedScratch<'a, f64>>,
    h_z_c: Option<PinnedScratch<'a, f64>>,
    h_z: Option<PinnedScratch<'a, f64>>,
    h_lxl: PinnedScratch<'a, f64>,
    h_coupling: PinnedScratch<'a, f64>,
    h_theta: PinnedScratch<'a, f64>,
    h_term: PinnedScratch<'a, f64>,
    field: Field<'a>,
    h_lxf: PinnedScratch<'a, f64>,
    /// The field's terms' host ends ([`Sa::split`]'s `squares`).
    pub h_squares: Option<PinnedScratch<'a, f64>>,
}

/// The extents a root's tenants are laid at ([`SaSpans::new`]).
pub struct SaShape<'a> {
    /// `n_ao`.
    pub n: usize,
    /// `(n_mo, n_core, n_act)`.
    pub orbitals: (usize, usize, usize),
    /// The determinants a root.
    pub dim: usize,
    /// The average's weights.
    pub weights: &'a [f64],
    /// The most atoms a run of the walk takes.
    pub most: usize,
    /// The most atoms a run of L_xλ's takes.
    pub own: usize,
    /// The atoms.
    pub n_atom: usize,
    /// The packed pairs.
    pub count: usize,
}

impl SaSpans {
    /// The tenants (the type's doc) appended to `device` and `pinned`, over
    /// `dims`' fit, the strings `sets` and their sigma's `sigma`, at
    /// `shape`.
    ///
    /// # Errors
    /// The third derivative's, [`sa_terms::Spans::new`]'s and
    /// [`root_rotation::Spans::new`]'s.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        sets: &(StringSet, StringSet),
        sigma: &SigmaSpans,
        shape: &SaShape<'_>,
    ) -> Result<Self> {
        let SaShape {
            n,
            orbitals,
            dim,
            weights,
            most,
            own,
            n_atom,
            count,
        } = *shape;
        let (roots, q) = (weights.len(), dims.n_aux);
        let n3 = 3 * n_atom;
        let theta = rotating_pairs(weights).filter(|&p| p).count();
        let size = count + dim * roots + theta;
        // The field's three columns past the coordinates'.
        let nx = n3 + DIPOLE;
        let walk = derivative::Spans::new((device, pinned), dims, sigma, orbitals, (roots, own));
        let op = third_derivative::Spans::new(
            (device, pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            roots,
        )?;
        let terms = sa_terms::Spans::new(
            (device, pinned),
            dims,
            orbitals,
            (dim, weights),
            (most, own),
        )?;
        let rotation = root_rotation::Spans::new((device, pinned), (&sets.0, &sets.1), orbitals)?;
        Ok(Self {
            walk,
            op,
            terms,
            rotation,
            m1: device.span(3 * q * q),
            z: device.span(size),
            h_m1: pinned.span(3 * q * q),
            h_sx: pinned.span(n3 * n * n),
            h_hx: pinned.span(n3 * n * n),
            h_vx: pinned.span(n3 * n * n),
            h_z_o: pinned.span(count),
            h_z_c: pinned.span(dim * roots),
            h_z: pinned.span(size),
            h_lxl: pinned.span(n3 * size),
            h_coupling: pinned.span(nx * roots * roots),
            h_theta: pinned.span(n3 * roots * roots),
            h_term: pinned.span(n3 * n3 * roots),
            field: FieldSpans::new(device, pinned, n, orbitals.0, false, false),
            h_lxf: pinned.span(DIPOLE * size),
            h_squares: pinned.span((n3 + 2 * nx) * nx),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Sa<'a> {
        let (dev, pin) = (
            |span| scratch.device(GPU0, span),
            |span| scratch.pinned(GPU0, span),
        );
        Sa {
            walk: self.walk.carve(scratch),
            op: self.op.carve(scratch),
            terms: self.terms.carve(scratch),
            rotation: self.rotation.carve(scratch),
            m1: dev(self.m1),
            z: dev(self.z),
            h_m1: Some(pin(self.h_m1)),
            h_sx: pin(self.h_sx),
            h_hx: pin(self.h_hx),
            h_vx: pin(self.h_vx),
            h_z_o: Some(pin(self.h_z_o)),
            h_z_c: Some(pin(self.h_z_c)),
            h_z: Some(pin(self.h_z)),
            h_lxl: pin(self.h_lxl),
            h_coupling: pin(self.h_coupling),
            h_theta: pin(self.h_theta),
            h_term: pin(self.h_term),
            field: self.field.carve(scratch),
            h_lxf: pin(self.h_lxf),
            h_squares: Some(pin(self.h_squares)),
        }
    }
}

/// What the operator's terms are taken at ([`Sa::operator_terms`]): the
/// fit, the field's site, `casscf_response`'s z, the point and Λ.
pub struct OperatorAt<'a> {
    /// The fitted manager.
    pub manager: &'a EriManager,
    /// The fit's dimensions.
    pub dims: &'a EriDims,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The aux basis.
    pub aux: &'a BasisSet,
    /// The host pool h^F's integrals run on.
    pub pool: &'a HostPool,
    /// The dipole's origin, bohr.
    pub origin: [f64; 3],
    /// The atoms.
    pub n_atom: usize,
    /// z_o on gpu0.
    pub z_o: Part<'a, f64>,
    /// z_c on gpu0.
    pub z_c: Part<'a, f64>,
    /// Every pair's Θ, on the host.
    pub theta: &'a [f64],
    /// C on gpu0, `n_ao × n_mo`.
    pub c: Part<'a, f64>,
    /// h on gpu0, `n_ao²`.
    pub h: Part<'a, f64>,
    /// The strings on gpu0, α then β.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The roots on gpu0, `dim × n_roots`.
    pub roots: Part<'a, f64>,
    /// The weights the operator is taken at.
    pub weights: &'a [f64],
    /// The pairs Θ is laid at, Λ's.
    pub rotations: Rotations,
    /// Λ's columns.
    pub lambda: &'a Columns<'a>,
    /// The columns a batch.
    pub k: usize,
    /// Root I's one-hot stacks.
    pub rhs: &'a Rhs<'a>,
}

/// Where the operator's terms go ([`Sa::operator_terms`]).
pub struct OperatorTerms<'a> {
    /// L_xλ Λ, `(x, y)` at `x n_x + y`.
    pub lxl: &'a mut [f64],
    /// Λᵀ T(·, Λ, z), `(x, y)` at `x n_x + y`.
    pub third: &'a mut [f64],
    /// λ^xᵀ L_λF, `(x, c)` at `3 x + c`.
    pub lxf: &'a mut [f64],
}

/// The columns a root's parameter Hessian is taken over
/// ([`ColumnBlock::root_hessian`]) and the weights that scale its rows.
pub struct RootColumns<'a> {
    /// Λ's columns.
    pub lambda: &'a Columns<'a>,
    /// The columns a batch.
    pub k: usize,
    /// The average's weights, which name Θ's pairs.
    pub weights: &'a [f64],
    /// The one-hot weights the rows are scaled at.
    pub one_hot: &'a [f64],
}

/// What the eliminated pairs' terms are taken at ([`Sa::rotation_term`],
/// [`Sa::rotation_field`]).
pub struct RotationAt<'a, 'p> {
    /// The strings on gpu0, α then β.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The point: F^I, ppaa, papa and the roots at the average's weights,
    /// which name the pairs.
    pub point: &'a Point<'p>,
    /// The roots' energies.
    pub energies: &'a [f64],
    /// The root read out.
    pub root: usize,
    /// The coordinates, `3 n_atom`.
    pub n3: usize,
    /// The stacks' H̃^x, the field's columns past the coordinates'.
    pub hamiltonian: &'a [f64],
    /// Λ's orbital part, the field's columns past the coordinates'.
    pub lambda_orbital: &'a [f64],
}

/// Holds the layout of a block of `k` columns of the operator's layout.
///
/// On gpu0 the columns in and their covectors out, pinned their host end:
/// what a root's products go through ([`ColumnBlock::root_hessian`],
/// [`Sa::operator_terms`]), the one-hot product of dynamic weights' CP
/// columns among them, which reads nothing of [`SaSpans`].
pub struct ColumnBlockSpans {
    v: Span<f64>,
    y: Span<f64>,
    h_io: Span<f64>,
}

/// [`ColumnBlockSpans`] carved, the host end home between reads.
pub struct ColumnBlock<'a> {
    v: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

impl ColumnBlockSpans {
    /// The tenants appended to `device` and `pinned`, for `k` columns of
    /// `size` parameters, the packed pairs, the CI rows and the rotating
    /// pairs.
    pub fn new(device: &mut Layout, pinned: &mut Layout, k: usize, size: usize) -> Self {
        Self {
            v: device.span(k * size),
            y: device.span(k * size),
            h_io: pinned.span(k * size),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> ColumnBlock<'a> {
        ColumnBlock {
            v: scratch.device(GPU0, self.v),
            y: scratch.device(GPU0, self.y),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

impl ColumnBlock<'_> {
    /// Root I's Λᵀ ∇²E_I Λ into `into` (`(x, y)` at `x 3 n_atom + y`):
    /// `relaxed`, H at root I's RDMs and Fock and H̃ at the average's
    /// weights moved to the one-hot ones, its coupled product over `at`'s
    /// Λ in batches of its `k` columns, each column's rows scaled to the
    /// energy's (CI rows `2 w_r`, Θ rows `2 (w_r − w_s)` at the one-hot
    /// weights) and paired with every column of Λ. With `covectors` each column's scaled product
    /// `∇²E_I λ^y`, the energy's rows, is added at column y of its three
    /// stacks (over the pairs, the CI rows and the rotating pairs) in
    /// place of the pairing, and `into` is not written.
    ///
    /// # Errors
    /// The product's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end with it.
    pub fn root_hessian(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        at: &RootColumns<'_>,
        into: &mut [f64],
        mut covectors: Option<&mut [&mut [f64]; 3]>,
    ) -> Status {
        let RootColumns {
            lambda,
            k,
            weights,
            one_hot,
        } = *at;
        let (o, c, p) = (lambda.count, lambda.rows, lambda.pairs);
        let n3 = lambda.orbital.len() / o;
        let dim = c / one_hot.len();
        // Θ's pairs and each one's scale 2 (w_r − w_s) at the one-hot weights.
        let r = one_hot.len();
        let scale = |at: usize| {
            let mut pairs = (0..r)
                .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                .zip(rotating_pairs(weights))
                .filter_map(|(pair, rotates)| rotates.then_some(pair));
            pairs
                .nth(at)
                .map_or(0.0, |(low, high)| 2.0 * (one_hot[low] - one_hot[high]))
        };
        if covectors.is_none() {
            into.fill(0.0);
        }
        for first in (0..n3).step_by(k) {
            let kk = k.min(n3 - first);
            let on = held.gpu(GPU0).stream();
            let mut io = self.h_io.take().expect("the block's host end is home");
            io[..kk * o].copy_from_slice(&lambda.orbital[first * o..][..kk * o]);
            io[kk * o..kk * (o + c)].copy_from_slice(&lambda.ci[first * c..][..kk * c]);
            io = turn_read!(on.upload(&mut part_mut(&mut self.v, 0, kk * (o + c)), io)?)?;
            let (rows, _) = io.split_at_mut(kk * p);
            let mut y = part_mut(&mut self.y, 0, kk * (o + c));
            let (mut y_o, mut y_c) = split_at_mut(&mut y, kk * o);
            relaxed.apply_coupled(
                held,
                kk,
                (
                    &part(&self.v, 0, kk * o),
                    &part(&self.v, kk * o, kk * c),
                    &lambda.theta[first * p..][..kk * p],
                ),
                (&mut y_o, &mut y_c, rows),
            )?;
            for (j, y) in (first..first + kk).enumerate() {
                if let Some([.., to]) = covectors.as_deref_mut() {
                    for (at, e) in to[y * p..][..p].iter_mut().enumerate() {
                        *e += scale(at) * io[j * p + at];
                    }
                    continue;
                }
                for x in 0..n3 {
                    into[x * n3 + y] += (0..p)
                        .map(|at| lambda.theta[x * p + at] * scale(at) * io[j * p + at])
                        .sum::<f64>();
                }
            }
            let on = held.gpu(GPU0).stream();
            io = turn_read!(on.download(io, &part(&self.y, 0, kk * (o + c)))?)?;
            for (j, y) in (first..first + kk).enumerate() {
                let (y_o, y_c) = (&io[j * o..][..o], &io[kk * o + j * c..][..c]);
                if let Some([to_o, to_c, _]) = covectors.as_deref_mut() {
                    for (e, v) in to_o[y * o..][..o].iter_mut().zip(y_o) {
                        *e += v;
                    }
                    for (at, (e, v)) in to_c[y * c..][..c].iter_mut().zip(y_c).enumerate() {
                        *e += 2.0 * one_hot[at / dim] * v;
                    }
                    continue;
                }
                for x in 0..n3 {
                    let orbital: f64 = (lambda.orbital[x * o..][..o].iter())
                        .zip(y_o)
                        .map(|(u, v)| u * v)
                        .sum();
                    let ci: f64 = (lambda.ci[x * c..][..c].iter())
                        .zip(y_c)
                        .enumerate()
                        .map(|(at, (u, v))| 2.0 * one_hot[at / dim] * u * v)
                        .sum();
                    into[x * n3 + y] += orbital + ci;
                }
            }
            self.h_io = Some(io);
        }
        Ok(())
    }
}

impl Sa<'_> {
    /// The operator's two terms (the module doc's) into `into`'s `lxl` and
    /// `third` (x over the `3 n_atom` coordinates and y over Λ's `n_x`
    /// columns, the field's three last), and λ^xᵀ L_λF into its `lxf`: S^x,
    /// h^x and M¹ as the step filled them ([`Sa::first_derivatives`]), z
    /// from `casscf_response`'s z_o and z_c on gpu0 and every pair's Θ in
    /// the operator's layout, [`ThirdDerivative::with_rotations`] there at
    /// `at`'s C, h, sets and roots at its weights, Θ at its rotations'
    /// pairs (Λ's), Λᵀ T(·, Λ, z) by [`ThirdDerivative::apply`] through
    /// `block` in batches of `k` columns, then L_xλ by
    /// [`sa_terms::Tenants::lxl`] over the same operator with `rhs`, root
    /// I's one-hot stacks (their coordinates' columns), and L_xλ Λ; then
    /// h^F at C on gpu0, its dipole integrals the basis's about the origin
    /// on the pool, and [`sa_terms::Tenants::lxf`] over the same operator
    /// with `rhs`' field columns, then λ^x · L_λF. With `covectors` the two
    /// terms' covectors before their pairing, `T(·, λ^y, z)` at column y
    /// and L_xλ at column x, the energy's rows, are added to its three
    /// stacks (as [`ColumnBlock::root_hessian`]'s) in place of `into`'s
    /// three, which are not written, and no field term is taken.
    ///
    /// # Errors
    /// The parts' and a read's.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end with it.
    pub fn operator_terms(
        &mut self,
        block: &mut ColumnBlock<'_>,
        at: &OperatorAt<'_>,
        held: &mut Held<'_>,
        into: OperatorTerms<'_>,
        mut covectors: Option<&mut [&mut [f64]; 3]>,
    ) -> Status {
        let OperatorAt {
            manager,
            dims,
            basis,
            aux,
            c,
            lambda,
            rhs,
            ..
        } = *at;
        let OperatorTerms { lxl, third, lxf } = into;
        let (o, size) = (lambda.count, lambda.size());
        let nx = lambda.orbital.len() / o;
        let n3 = 3 * at.n_atom;
        self.operator_z(at, held)?;

        let terms = scope!(info, "third");
        let mut op = ThirdDerivative::with_rotations(
            manager,
            (dims, basis),
            held,
            (c, at.h),
            at.sets,
            (at.roots, at.weights),
            part(&self.z, 0, size),
            &mut self.op,
            at.rotations,
        )?;
        third_term(&mut op, held, at, block, third, covectors.as_deref_mut())?;
        drop(terms);

        let _lxl = scope!(info, "lxl");
        // The stacks' coordinates' columns, and the field's past them.
        let columns = rhs.orbital.len() / o;
        let parts = [rhs.orbital, rhs.ci, rhs.theta].map(|stack| {
            let per = stack.len() / columns;
            stack.split_at(n3 * per)
        });
        let coordinates = Rhs {
            orbital: parts[0].0,
            ci: parts[1].0,
            theta: parts[2].0,
            weights: rhs.weights,
        };
        let field_rhs = (columns > n3).then(|| Rhs {
            orbital: parts[0].1,
            ci: parts[1].1,
            theta: parts[2].1,
            weights: rhs.weights,
        });
        let q = dims.n_aux;
        self.terms.lxl(
            manager,
            (dims, (basis, aux)),
            held,
            (&mut self.walk, &mut op),
            (&self.h_sx[..], &self.h_hx[..]),
            part(&self.m1, 0, 3 * q * q),
            c,
            Some(&coordinates),
            &mut self.h_lxl[..n3 * size],
        )?;
        if let Some(to) = covectors {
            for x in 0..n3 {
                add_covector(to, x, &self.h_lxl[x * size..(x + 1) * size], lambda);
            }
            return Ok(());
        }
        for x in 0..n3 {
            for y in 0..nx {
                lxl[x * nx + y] = lambda.dot(y, &self.h_lxl[x * size..(x + 1) * size]);
            }
        }
        let Some(rhs) = field_rhs else {
            return Ok(());
        };
        let site = FieldAt {
            basis,
            pool: at.pool,
            origin: at.origin,
            n_atom: at.n_atom,
            s_x: &self.h_sx[..],
            c,
            n: dims.n_ao,
            m: dims.n_ao,
        };
        let h_f = self.field.integrals(&site, held)?;
        let into = &mut self.h_lxf[..DIPOLE * size];
        self.terms.lxf(held, &mut op, h_f, Some(&rhs), into)?;
        for (at, e) in lxf.iter_mut().enumerate() {
            let (x, c) = (at / DIPOLE, at % DIPOLE);
            *e = lambda.dot(x, &self.h_lxf[c * size..(c + 1) * size]);
        }
        Ok(())
    }

    /// z in the operator's layout on gpu0, z_o, z_c, then Θ where it
    /// rotates, and M¹ beside it. Its scope `integrals`.
    fn operator_z(&mut self, at: &OperatorAt<'_>, held: &mut Held<'_>) -> Status {
        let (o, rows) = (at.lambda.count, at.lambda.rows);
        let _integrals = scope!(info, "integrals");
        let h_m1 = self.h_m1.take().expect("M¹'s host end is home");
        // z in the operator's layout: z_o, z_c, then Θ where it rotates.
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(
                self.h_z_o.take().expect("z_o's read is home"),
                &part(&at.z_o, 0, o),
            )?
            .join(on.download(
                self.h_z_c.take().expect("z_c's read is home"),
                &part(&at.z_c, 0, rows),
            )?)?;
        let (h_z_o, h_z_c) = turn_read!(reads)?;
        let mut z = self.h_z.take().expect("z's host end is home");
        z[..o].copy_from_slice(&h_z_o[..o]);
        z[o..o + rows].copy_from_slice(&h_z_c[..rows]);
        let mut slot = o + rows;
        for (value, rotates) in at.theta.iter().zip(at.rotations.pairs(at.weights)) {
            if rotates {
                z[slot] = *value;
                slot += 1;
            }
        }
        drop(on.upload(&mut self.m1, h_m1)?);
        self.h_z = Some(turn_read!(on.upload(&mut self.z, z)?)?);
        Ok(())
    }

    /// M¹'s, S^x's, h^x's and V^x's host ends, every coordinate's, for the
    /// step to fill from `hessian_shell`'s store (or built past its host
    /// cap) before [`Sa::operator_terms`] uploads M¹ and reads the rest.
    ///
    /// # Panics
    /// If M¹'s host end is not home: an earlier call failed partway.
    pub fn first_derivatives(&mut self) -> (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
        let m1 = self.h_m1.as_mut().expect("M¹'s host end is home");
        (m1, &mut self.h_sx, &mut self.h_hx, &mut self.h_vx)
    }

    /// The eliminated pairs' term (`docs/casscf_hessian.md`, "Root
    /// rotations") by [`root_rotation::Tenants::run`] at `at`'s point, from
    /// the stacks' H̃^x and Λ's orbital part over the coordinates, at the
    /// roots' energies; its root's read out into `into`, `n3²`, zero when
    /// no pair holding it is equal.
    ///
    /// # Errors
    /// The run's.
    pub fn rotation_term(
        &mut self,
        held: &mut Held<'_>,
        at: &RotationAt<'_, '_>,
        into: &mut [f64],
    ) -> Status {
        let RotationAt {
            sets,
            point,
            energies,
            root,
            n3,
            hamiltonian,
            lambda_orbital,
        } = *at;
        let (r, x2) = (point.weights.len(), n3 * n3);
        let rr = r * r;
        let count = lambda_orbital.len() / (n3 + DIPOLE);
        self.rotation.run(
            held,
            sets,
            point,
            energies,
            (&hamiltonian[..n3 * rr], &lambda_orbital[..n3 * count]),
            &mut root_rotation::Rotations {
                coupling: &mut self.h_coupling[..n3 * rr],
                theta: &mut self.h_theta[..n3 * rr],
                term: &mut self.h_term[..x2 * r],
            },
        )?;
        into.copy_from_slice(&self.h_term[root * x2..(root + 1) * x2]);
        Ok(())
    }

    /// The field's eliminated pairs' term (`docs/casscf_hessian.md`, "The
    /// dipole derivative", "Root rotations") into `field_terms`' `rotation`
    /// ([`FIELD_TERMS`]' order, `n3 × 3` each), after the
    /// coordinates' ℋ^x in the coupling: ℋ^F by
    /// [`root_rotation::Tenants::coupling`] at `at`'s point, from the
    /// stacks' H̃^F (its columns past the coordinates') and λ^F's orbital
    /// part, then its root's 2 Σ_s ℋ^x_Is ℋ^F_Is / (E_I − E_s) by
    /// [`root_rotation::term`] at the roots' energies, the field second.
    ///
    /// # Errors
    /// The coupling's and the term's.
    pub fn rotation_field(
        &mut self,
        held: &mut Held<'_>,
        at: &RotationAt<'_, '_>,
        field_terms: &mut [f64],
    ) -> Status {
        let RotationAt {
            sets,
            point,
            energies,
            root,
            n3,
            hamiltonian,
            lambda_orbital,
        } = *at;
        let (r, f2) = (point.weights.len(), n3 * DIPOLE);
        let rr = r * r;
        let (nx, count) = (n3 + DIPOLE, lambda_orbital.len() / (n3 + DIPOLE));
        let (h_x, h_f) = self.h_coupling.split_at_mut(n3 * rr);
        let h_f = &mut h_f[..DIPOLE * rr];
        let field = (
            &hamiltonian[n3 * rr..nx * rr],
            &lambda_orbital[n3 * count..nx * count],
        );
        self.rotation.coupling(held, sets, point, field, h_f)?;
        let into = &mut self.h_term[..f2 * r];
        root_rotation::term(point.weights, energies, (&h_x[..n3 * rr], h_f), into)?;
        let last = FIELD_TERMS.len() - 1;
        let to = &mut field_terms[last * f2..(last + 1) * f2];
        for (at, e) in to.iter_mut().enumerate() {
            let (x, c) = (at / DIPOLE, at % DIPOLE);
            *e = into[x + n3 * (c + DIPOLE * root)];
        }
        Ok(())
    }

    /// A state average's terms over Λ's `nx` columns, the field's three past
    /// the `n3` coordinates': from `squares`, λ^x · ∇²E_I λ^y (`nx × nx`),
    /// then L_xλ λ^y and λ^x · T(·, λ^y, z) (`n3 × nx` each), the
    /// coordinates' blocks into `terms`' `lxlambda_lambda`, `root_hessian`
    /// and `third` (`n3²` each), and the field's columns into
    /// `field_terms`' (`n3 × 3` each, [`FIELD_TERMS`]' order, then with
    /// dynamic weights `dynamic_first` and `dynamic_second`) beside
    /// `lambda_lxf`, λ^xᵀ L_λF, and `rotation`, already there; the field
    /// block `field` their sum.
    pub fn split(
        squares: &[f64],
        n3: usize,
        nx: usize,
        terms: &mut [f64],
        field_terms: &mut [f64],
        field: &mut [f64],
    ) {
        let (x2, f2) = (n3 * n3, n3 * DIPOLE);
        let (root, rest) = squares.split_at(nx * nx);
        let (lxl, third) = rest.split_at(n3 * nx);
        // The coordinates' order: lxlambda_lambda, root_hessian, third.
        for (term, from) in [lxl, root, third].into_iter().enumerate() {
            for x in 0..n3 {
                let to = &mut terms[term * x2 + x * n3..][..n3];
                to.copy_from_slice(&from[x * nx..][..n3]);
            }
        }
        // The field's order (FIELD_TERMS): lxlambda_lambda, lambda_lxf,
        // root_hessian, third, rotation.
        for (term, from) in [(0, lxl), (2, root), (3, third)] {
            for x in 0..n3 {
                let to = &mut field_terms[term * f2 + x * DIPOLE..][..DIPOLE];
                to.copy_from_slice(&from[x * nx + n3..][..DIPOLE]);
            }
        }
        for (at, e) in field.iter_mut().enumerate() {
            *e = (field_terms.chunks_exact(f2)).map(|term| term[at]).sum();
        }
    }
}

/// Λᵀ T(·, Λ, z) into `third` by `op` over Λ in batches of `at.k` columns
/// through `block`, or with `covectors` each column's `T(·, λ^y, z)` added
/// at column y of its stacks.
fn third_term(
    op: &mut ThirdDerivative<'_, '_>,
    held: &mut Held<'_>,
    at: &OperatorAt<'_>,
    block: &mut ColumnBlock<'_>,
    third: &mut [f64],
    mut covectors: Option<&mut [&mut [f64]; 3]>,
) -> Status {
    let (lambda, k) = (at.lambda, at.k);
    let size = lambda.size();
    let (nx, n3) = (lambda.orbital.len() / lambda.count, 3 * at.n_atom);
    for first in (0..nx).step_by(k) {
        let kk = k.min(nx - first);
        let mut io = block.h_io.take().expect("the block's host end is home");
        for (j, x) in (first..first + kk).enumerate() {
            lambda.pack(x, &mut io[j * size..(j + 1) * size]);
        }
        let on = held.gpu(GPU0).stream();
        io = turn_read!(on.upload(&mut part_mut(&mut block.v, 0, kk * size), io)?)?;
        op.apply(
            held,
            kk,
            &part(&block.v, 0, kk * size),
            &mut part_mut(&mut block.y, 0, kk * size),
        )?;
        let on = held.gpu(GPU0).stream();
        io = turn_read!(on.download(io, &part(&block.y, 0, kk * size))?)?;
        for (j, y) in (first..first + kk).enumerate() {
            let column = &io[j * size..(j + 1) * size];
            if let Some(to) = covectors.as_deref_mut() {
                add_covector(to, y, column, lambda);
                continue;
            }
            for x in 0..n3 {
                third[x * nx + y] = lambda.dot(x, column);
            }
        }
        block.h_io = Some(io);
    }
    Ok(())
}

/// The covector `column`, in the operator's layout of `lambda`'s parts,
/// added at column `x` of the stacks `to` (over the pairs, the CI rows and
/// the rotating pairs).
fn add_covector(to: &mut [&mut [f64]; 3], x: usize, column: &[f64], lambda: &Columns<'_>) {
    let (o, c, p) = (lambda.count, lambda.rows, lambda.pairs);
    let parts = [(0, o), (o, c), (o + c, p)];
    for (stack, (from, len)) in to.iter_mut().zip(parts) {
        for (e, v) in stack[x * len..][..len]
            .iter_mut()
            .zip(&column[from..from + len])
        {
            *e += v;
        }
    }
}
