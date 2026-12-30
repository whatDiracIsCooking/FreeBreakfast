//! `casscf_cubic_response`'s body (`docs/casscf_cubic.md`, "Steps"): the
//! groups k = 2, 1 and 0, [`k2`](k2()) over every coordinate, then
//! [`k1`](k1()) and [`k0`](k0()), each into its own accumulator for
//! `cubic_e2.npy` to `cubic_e0.npy`. The cubic is these three and the
//! `df_cubic` step's [`k3`](super::k3()) (eq. sa: the 2n + 1 form over
//! λ^x, z and z^x, no second-order response).
//!
//! State-specific, [`response`]: no z^x is solved. At root I of a state
//! average at fixed weights, [`response_averaged`]: the same groups by
//! [`k2_averaged`] and by [`k1`](k1()) and [`k0`](k0()) at z and z^x,
//! z^x the caller's from [`crate::cubic::response::solve`] on the
//! operator λ^x was solved on, and k = 3 is [`k3_averaged`](super::k3_averaged()).
//! [`k1`](k1()) and [`k0`](k0()) read columns at [`Rotations::Every`]:
//! with every pair rotating that is the operator's layout; past an
//! equal-weight pair λ^x, z and z^x are padded to it with a zero Θ there,
//! which each multilinear term reads as the pair's absence.
//!
//! **An equal-weight block holding root I** (`docs/casscf_cubic.md`, "Root
//! rotations", eq. elim) adds its three terms from the solve's ℍ^x and
//! φ^x: [`rotation::second`], `2 Σ_s φ^z_Is ℍ^xy_Is` as E_xy and its
//! response terms at `2 Σ_s φ^z_Is d_Is` (the page's "Equal-weight pairs"
//! decision), into e2; the two sums of products of ℍ^x
//! ([`rotation::sums`]) into e1; and each pair's ℍ^xy_Is
//! ([`rotation::coupling`]) for the pair bound's χ.
//!
//! **E_ρ's**, [`mixture`]: the groups at z = 0 summed over the roots at
//! ρ, every pair's rotation a parameter (`docs/nevpt2_cubic.md`, "A QD
//! state"), each root's own terms at its one-hot weights over
//! [`ResponseSpans::mixture`]'s spans; no equal-weight pair is
//! eliminated.
//!
//! [`k2`](k2()) holds one coordinate's first-order density on the device
//! at a time, so its run is every coordinate; the walks' runs of atoms,
//! `most`, are what a smaller `[eri] mem_per_gpu` narrows.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{
    K2Average, K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k1, k2,
    k2_averaged, k2_least, k10_least,
};
use crate::cubic::rotation;
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;

/// The GPU the padded columns and eq. elim's host ends live on.
const GPU0: usize = 0;

/// The `(device, pinned)` bytes of the ERI buffer [`response`]'s manager
/// calls take at their least, at `(n_mo, n_core, n_act)` orbitals over
/// `n_gpus` GPUs: the larger of [`k2_least`] and [`k10_least`].
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::df_cubic::{k2_least, response_least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = response_least(&dims, &aux, (14, 1, 4), 1);
/// assert!(least.0 >= k2_least(&dims, &aux, (14, 1, 4), 1).0);
/// ```
#[must_use]
pub fn response_least(
    dims: &EriDims,
    aux: &BasisSet,
    orbitals: (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let (a, b) = (
        k2_least(dims, aux, orbitals, n_gpus),
        k10_least(dims, aux, orbitals.0),
    );
    (a.0.max(b.0), a.1.max(b.1))
}

/// Holds the layout of the scratch of [`response`] on gpu0.
///
/// In order: [`K2Spans`] first, then [`K10Spans`] past it; past an
/// equal-weight pair, the padded columns and eq. elim's tenants
/// ([`Self::averaged`]) past those. A caller's own tenants go past
/// [`Self::bytes`], and at an average before [`Self::averaged`]'s too.
pub struct ResponseSpans {
    k2: K2Spans,
    k10: K10Spans,
    pad: Option<Pad>,
    mix: Option<[Span<f64>; 2]>,
    bytes: (usize, usize),
}

/// The tenants past an equal-weight pair: λ^x, z and z^x at
/// [`Rotations::Every`] on the host (`3 n_atom`, one and `3 n_atom`
/// columns); and when root I's pair is one, [`rotation::Spans`] at its
/// one-hot weights and the diagonal sum's `(3 n_atom)³` host accumulator.
struct Pad {
    weights: Vec<f64>,
    root: usize,
    columns: [Span<f64>; 3],
    elim: Option<(rotation::Spans, Span<f64>)>,
}

/// [`ResponseSpans`] carved for one body ([`ResponseSpans::carve`]).
pub struct ResponseTenants<'a> {
    k2: K2Tenants<'a>,
    k10: K10Tenants<'a>,
    pad: Option<PadTenants<'a>>,
    /// [`mixture`]'s: λ^z at a root's one-hot layout, then one group's
    /// `(3 n_atom)³` at one root.
    mix: Option<[PinnedScratch<'a, f64>; 2]>,
}

/// [`Pad`] carved.
struct PadTenants<'a> {
    weights: Vec<f64>,
    root: usize,
    columns: [PinnedScratch<'a, f64>; 3],
    elim: Option<(rotation::Tenants<'a>, PinnedScratch<'a, f64>)>,
}

/// An equal-weight block's ℍ^x and φ^x, as [`response_averaged`] takes
/// them, and the rows it writes ℍ^xy_Is into.
type Block<'a> = Option<(&'a [f64], &'a [f64], &'a mut [f64])>;

/// Whether a pair holding root `root` of `weights` is eliminated (equal
/// weights, [`rotating_pairs`]' rule).
fn in_block(weights: &[f64], root: usize) -> bool {
    let r = weights.len();
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    (pairs.zip(rotating_pairs(weights)))
        .any(|((low, high), rotates)| !rotates && (low == root || high == root))
}

/// `columns` columns of `from`, in the operator's layout at `weights`
/// (Θ at the rotating pairs), into `to` at [`Rotations::Every`] with a
/// zero Θ at each equal-weight pair.
fn pad_columns(weights: &[f64], from: &[f64], to: &mut [f64], columns: usize) {
    let (unequal, every) = (from.len() / columns, to.len() / columns);
    let head = unequal - Rotations::Unequal.slots(weights);
    for (source, column) in from.chunks_exact(unequal).zip(to.chunks_exact_mut(every)) {
        let (rows, theta) = column.split_at_mut(head);
        rows.copy_from_slice(&source[..head]);
        let mut slots = source[head..].iter();
        for (to, rotates) in theta.iter_mut().zip(rotating_pairs(weights)) {
            *to = match rotates {
                true => *slots.next().unwrap_or(&0.0),
                false => 0.0,
            };
        }
    }
}

impl ResponseSpans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the root's strings `sets`, the walks in
    /// runs of at most `most` atoms: the step's `mem_budget` declares
    /// [`Self::bytes`] on gpu0 and [`Self::others`] on every other GPU.
    ///
    /// # Errors
    /// [`K2Spans::new`]'s and [`K10Spans::new`]'s.
    pub fn new(
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<ResponseSpans> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let k2 = K2Spans::new((dims, n_atom), orbitals, (&sets.0, &sets.1), most)?;
        let _: Span<u8> = device.span(k2.bytes().0);
        let _: Span<u8> = pinned.span(k2.bytes().1);
        ResponseSpans::lay(
            k2,
            (&mut device, &mut pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            None,
        )
    }

    /// [`Self::new`]'s layout at root `root` of a state average at fixed
    /// `weights` over the roots of `sets`, for [`response_averaged`], the
    /// next tenants of `device` and `pinned` on gpu0: the step lays its own
    /// before them, as z^x's [`crate::df_hessian::cp_layout`], and declares
    /// what the two hold. Past an equal-weight pair, the padded columns,
    /// and when root I's pair is one eq. elim's [`rotation::Spans`] and
    /// accumulator, after [`K10Spans`].
    ///
    /// # Errors
    /// [`K2Spans::averaged`]'s, [`K10Spans::new`]'s and
    /// [`rotation::Spans::new`]'s.
    #[debug_requires(lt!(root, weights.len()), "the root is one of the average's")]
    pub fn averaged(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        (weights, root): (&[f64], usize),
        most: usize,
    ) -> Result<ResponseSpans> {
        let k2 = K2Spans::averaged(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            (&sets.0, &sets.1),
            (weights, root),
            most,
        )?;
        ResponseSpans::lay(
            k2,
            (device, pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            Some((weights, root)),
        )
    }

    /// [`K10Spans`] past `k2` in `layouts`, at `average` as
    /// [`K10Spans::new`] takes it.
    fn lay(
        k2: K2Spans,
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        average: Option<(&[f64], usize)>,
    ) -> Result<ResponseSpans> {
        let (device, pinned) = layouts;
        let k10 = K10Spans::new(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            average,
        )?;
        let pad = match average {
            Some((weights, root))
                if Rotations::Unequal.slots(weights) < Rotations::Every.slots(weights) =>
            {
                let n3 = 3 * n_atom;
                let dim = sets.0.count() * sets.1.count();
                let pairs = crate::orbital_pairs::Pairs::new(orbitals.0, orbitals.1, orbitals.2)?;
                let size = pairs.count() + dim * weights.len() + Rotations::Every.slots(weights);
                let columns = [n3 * size, size, n3 * size].map(|l| pinned.span(l));
                let elim = match in_block(weights, root) {
                    false => None,
                    true => {
                        let one_hot: Vec<f64> = (0..weights.len())
                            .map(|r| f64::from(u8::from(r == root)))
                            .collect();
                        let spans = rotation::Spans::new(
                            (&mut *device, &mut *pinned),
                            (dims, n_atom),
                            orbitals,
                            (&sets.0, &sets.1),
                            &one_hot,
                            most,
                        )?;
                        Some((spans, pinned.span(n3.pow(3))))
                    }
                };
                Some(Pad {
                    weights: weights.to_vec(),
                    root,
                    columns,
                    elim,
                })
            }
            _ => None,
        };
        Ok(ResponseSpans {
            k2,
            k10,
            pad,
            mix: None,
            bytes: (device.bytes(), pinned.bytes()),
        })
    }

    /// [`mixture`]'s layout over the `n_roots` roots of `sets`, the next
    /// tenants of `device` and `pinned` on gpu0, as [`Self::averaged`]'s:
    /// [`K2Spans`] and [`K10Spans`] at no average, then pinned λ^z at a
    /// root's one-hot layout and one group's `(3 n_atom)³` at one root.
    ///
    /// # Errors
    /// [`K2Spans::new`]'s and [`K10Spans::new`]'s.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom) && le!(1, n_roots),
        "a run is at least one atom and at most every atom, and a root"
    )]
    pub fn mixture(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        n_roots: usize,
        most: usize,
    ) -> Result<ResponseSpans> {
        let k2 = K2Spans::roots(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            (&sets.0, &sets.1),
            n_roots,
            most,
        )?;
        let k10 = K10Spans::roots(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            n_roots,
        )?;
        let n3 = 3 * n_atom;
        let dim = sets.0.count() * sets.1.count();
        let count = crate::orbital_pairs::Pairs::new(orbitals.0, orbitals.1, orbitals.2)?.count();
        let one_hot = count + dim * n_roots + n_roots - 1;
        let mix = Some([pinned.span(n3 * one_hot), pinned.span(n3.pow(3))]);
        Ok(ResponseSpans {
            k2,
            k10,
            pad: None,
            mix,
            bytes: (device.bytes(), pinned.bytes()),
        })
    }

    /// The `(device, pinned)` bytes on gpu0, the manager's tenants included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }

    /// The `(device, pinned)` bytes on every other GPU: the larger of
    /// [`K2Spans::others`] and, at an equal-weight block holding the root,
    /// [`rotation::Spans::others`].
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        let k2 = self.k2.others();
        let elim = (self.pad.as_ref().and_then(|p| p.elim.as_ref()))
            .map_or((0, 0), |(spans, _)| spans.others());
        (k2.0.max(elim.0), k2.1.max(elim.1))
    }

    /// Whether root I's pair is equal-weight, so that
    /// [`response_averaged`] takes the solve's ℍ^x and φ^x.
    #[must_use]
    pub fn holds_block(&self) -> bool {
        self.pad.as_ref().is_some_and(|p| p.elim.is_some())
    }

    /// The tenants carved from `scratch`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> ResponseTenants<'a> {
        let pin = |span| scratch.pinned(GPU0, span);
        ResponseTenants {
            k2: self.k2.carve(scratch),
            k10: self.k10.carve(scratch),
            pad: self.pad.map(|p| PadTenants {
                weights: p.weights,
                root: p.root,
                columns: p.columns.map(pin),
                elim: p
                    .elim
                    .map(|(spans, diagonal)| (spans.carve(scratch), pin(diagonal))),
            }),
            mix: self.mix.map(|spans| spans.map(pin)),
        }
    }
}

/// Adds the groups k = 2, 1 and 0 (the module's) into `groups`, each `(3
/// n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`.
///
/// It runs on gpu0 under the manager's lock and every GPU's, `sigma` and
/// `sets` the root's CI tables. k = 1 and k = 0 read h, C, the root and M¹
/// from `input`'s point and fit. The manager is made at a least holding
/// [`response_least`], the spans [`ResponseSpans::new`]'s.
///
/// # Errors
/// [`k2`](k2())'s, [`k1`](k1())'s and [`k0`](k0())'s, `Unsupported` for a
/// basis past the derivative kernels before anything is launched.
///
/// # Panics
/// As [`k2`](k2())'s, [`k1`](k1())'s and [`k0`](k0())'s.
#[track_caller]
pub fn response(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    groups: [&mut [f64]; 3],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        (input, None, None),
        groups,
    )
}

/// Runs [`response`] at root I of a state average at fixed weights (the
/// module's), its terms `average`'s, z^x solved by
/// [`crate::cubic::response::solve`].
///
/// `sigma` and `sets` are the average's CI tables and the spans
/// [`ResponseSpans::averaged`]'s. `block` is the solve's ℍ^x and φ^x
/// ([`crate::cubic::response::Response`]'s `coupling` and `phi`) when root
/// I's pair is equal-weight ([`ResponseSpans::holds_block`]), for eq. elim,
/// with the rows its ℍ^xy_Is is written into ([`rotation::coupling`]'s, zero
/// at the roots outside the block), for the pair bound's χ.
///
/// # Errors
/// As [`response`]'s and [`rotation::second`]'s.
///
/// # Panics
/// As [`k2_averaged`]'s, [`k1`](k1())'s, [`k0`](k0())'s and
/// [`rotation::second`]'s.
#[debug_requires(
    eq!(block.is_some(), tenants.pad.as_ref().is_some_and(|p| p.elim.is_some()))
        && block.as_ref().is_none_or(|(coupling, phi, hxy)| {
            let (n3, r) = (3 * input.basis.0.natoms() as usize, input.point.weights.len());
            let n = n3 * r * r;
            coupling.len() == n && phi.len() == n && hxy.len() == r * n3 * n3
        }),
    "ℍ^x and φ^x are given at an equal-weight block holding the root, R² a coordinate each, \
     and ℍ^xy's rows (3 n_atom)² a root"
)]
#[track_caller]
pub fn response_averaged(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, average, block): (&K2Inputs<'_>, &K2Average<'_>, Block<'_>),
    groups: [&mut [f64]; 3],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        (input, Some(average), block),
        groups,
    )
}

/// [`response`]'s and [`response_averaged`]'s body, `average` the latter's.
#[track_caller]
fn body(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, average, block): (&K2Inputs<'_>, Option<&K2Average<'_>>, Block<'_>),
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let n3 = 3 * input.basis.0.natoms() as usize;
    let ResponseTenants {
        k2: k2_spans,
        k10,
        pad,
        ..
    } = tenants;
    let k2_tenants = (k2_spans, &mut *sigma, sets);
    match average {
        None => k2(manager, dims, held, k2_tenants, input, 0..n3, e2)?,
        Some(average) => k2_averaged(manager, dims, held, k2_tenants, input, average, 0..n3, e2)?,
    }
    // Past an equal-weight pair, λ^x, z and z^x at every pair.
    let (lambda, z) = match (pad.as_mut(), average) {
        (Some(p), Some(average)) => {
            let [lambda, z, zx] = &mut p.columns;
            pad_columns(&p.weights, input.lambda, lambda, n3);
            pad_columns(&p.weights, average.z, z, 1);
            pad_columns(&p.weights, average.zx, zx, n3);
            (&lambda[..], Some((&z[..], &zx[..])))
        }
        _ => (input.lambda, average.map(|average| (average.z, average.zx))),
    };
    let operators = K10Inputs {
        basis: input.basis,
        h_c: (input.point.h, input.point.c),
        roots: input.point.roots,
        first: input.first,
        m1: input.fit.1,
        lambda,
        z,
    };
    k1(
        manager,
        dims,
        held,
        (&mut *k10, sets),
        &operators,
        0..n3,
        e1,
    )?;
    k0(
        manager,
        dims,
        held,
        (&mut *k10, sets),
        &operators,
        0..n3,
        e0,
    )?;
    // Eq. elim at an equal-weight block holding root I.
    let Some(p) = pad.as_mut() else {
        return Ok(());
    };
    let (Some((rotation_tenants, diagonal)), Some((coupling, phi, hxy))) = (p.elim.as_mut(), block)
    else {
        return Ok(());
    };
    let [lambda, _, _] = &p.columns;
    let elim = rotation::Inputs {
        basis: input.basis,
        charges: input.charges,
        point: input.point,
        root: p.root,
        active: input.active,
        rdms: input.rdms,
        fit: input.fit,
        first: input.first,
        lambda,
        phi,
    };
    rotation::second(
        manager,
        dims,
        held,
        (&mut *rotation_tenants, &mut *sigma, sets),
        &elim,
        e2,
    )?;
    hxy.fill(0.0);
    rotation::coupling(
        manager,
        dims,
        held,
        (rotation_tenants, sigma, sets),
        (&elim, &p.weights),
        hxy,
    )?;
    diagonal.fill(0.0);
    rotation::sums(&p.weights, p.root, (coupling, phi), (e1, diagonal));
    for (to, d) in e1.iter_mut().zip(diagonal.iter()) {
        *to += d;
    }
    Ok(())
}

/// Adds the groups k = 2, 1 and 0 of E_ρ = Σ_s ρ_s E_s into `groups`, with
/// every pair's rotation a parameter, the equal pairs' too
/// (`docs/nevpt2_cubic.md`, "A QD state").
///
/// Each group is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`: Σ_s ρ_s
/// of root s's D_xyz E_s past k = 3 at z = 0, each root's own terms at its
/// one-hot weights, so ρ may hold entries of either sign. `roots[s]` is root
/// s's [`K2Inputs`], its point at s's one-hot weights and its RDMs s's, its
/// λ^x at [`Rotations::Every`] (the packed pairs, every root's CI rows, then
/// Θ at every pair r < s), the same columns at every root. Each group runs
/// over `coordinates`, the entries whose three indices are all in it; a root
/// with ρ_s = 0 runs nothing. On gpu0 under the manager's lock and every
/// GPU's, `sigma` and `sets` the roots' CI tables, the spans
/// [`ResponseSpans::mixture`]'s; with the `df_cubic` step's
/// [`k3`](super::k3()) at each root, Σ_s ρ_s of it, the whole of D_xyz E_ρ.
///
/// # Errors
/// As [`response`]'s.
///
/// # Panics
/// As [`k2`](k2())'s, [`k1`](k1())'s and [`k0`](k0())'s.
#[debug_requires(tenants.mix.is_some(), "the spans are the mixture's")]
#[debug_requires(
    eq!(roots.len(), rho.len()) && le!(1, rho.len()),
    "a root's inputs a weight"
)]
#[debug_requires(
    roots.iter().all(|input| input.point.weights.len() == rho.len()
        && input.lambda.len() == roots[0].lambda.len()),
    "every root's point is over the roots, and λ^x the same columns"
)]
#[debug_requires(
    coordinates.clone().is_sorted_by(|a, b| a < b),
    "the coordinates are increasing"
)]
#[track_caller]
pub fn mixture(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (roots, rho): (&[K2Inputs<'_>], &[f64]),
    coordinates: impl Iterator<Item = usize> + Clone,
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let ResponseTenants {
        k2: k2_spans,
        k10,
        mix,
        ..
    } = tenants;
    let Some([columns, sum]) = mix.as_mut() else {
        return Ok(());
    };
    let r = rho.len();
    for (s, (input, &w)) in roots.iter().zip(rho).enumerate() {
        if w == 0.0 {
            continue;
        }
        let n3 = 3 * input.basis.0.natoms() as usize;
        let every = input.lambda.len() / n3;
        let one_hot = every - r * (r - 1) / 2 + r - 1;
        let columns = &mut columns[..n3 * one_hot];
        one_hot_columns((r, s), input.lambda, columns, n3);
        let at_root = K2Inputs {
            lambda: &columns[..],
            ..*input
        };
        let sum = &mut sum[..];
        sum.fill(0.0);
        for x in coordinates.clone() {
            k2(
                manager,
                dims,
                held,
                (&mut *k2_spans, &mut *sigma, sets),
                &at_root,
                x..x + 1,
                sum,
            )?;
        }
        add(w, sum, e2);
        k10.at_root(s);
        let operators = K10Inputs {
            basis: input.basis,
            h_c: (input.point.h, input.point.c),
            roots: input.point.roots,
            first: input.first,
            m1: input.fit.1,
            lambda: input.lambda,
            z: None,
        };
        sum.fill(0.0);
        k1(
            manager,
            dims,
            held,
            (&mut *k10, sets),
            &operators,
            coordinates.clone(),
            sum,
        )?;
        add(w, sum, e1);
        sum.fill(0.0);
        k0(
            manager,
            dims,
            held,
            (&mut *k10, sets),
            &operators,
            coordinates.clone(),
            sum,
        )?;
        add(w, sum, e0);
    }
    Ok(())
}

/// `w` times `from` added into `into`.
fn add(w: f64, from: &[f64], into: &mut [f64]) {
    for (to, v) in into.iter_mut().zip(from) {
        *to += w * v;
    }
}

/// `columns` columns of `from` at [`Rotations::Every`] over `r` roots
/// into `to` at root `s`'s one-hot layout: the pairs and CI rows as they
/// are, then Θ at the pairs holding s, in (low, high) order.
fn one_hot_columns((r, s): (usize, usize), from: &[f64], to: &mut [f64], columns: usize) {
    let (every, one_hot) = (from.len() / columns, to.len() / columns);
    let head = every - r * (r - 1) / 2;
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for (source, column) in from.chunks_exact(every).zip(to.chunks_exact_mut(one_hot)) {
        let (rows, theta) = column.split_at_mut(head);
        rows.copy_from_slice(&source[..head]);
        let holding = (source[head..].iter().zip(pairs.clone()))
            .filter(|(_, (low, high))| *low == s || *high == s);
        for (to, (from, _)) in theta.iter_mut().zip(holding) {
            *to = *from;
        }
    }
}
