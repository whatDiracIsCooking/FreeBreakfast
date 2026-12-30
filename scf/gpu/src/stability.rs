//! The SCF solution's stability check (the spec of the check is
//! `fb_steps`' `StabilityStep`'s page), the `stability` step's body.
//!
//! It finds
//! each kind's lowest eigenvalues of its orbital Hessian by
//! [`fb_recipes::davidson::Davidson`] over
//! [`OrbitalHessian`]'s product in that mode, the singlet's first; at an
//! open shell ROHF's, after its spin Fock matrices ([`check`]).
//!
//! - **The modes.** At a closed shell the singlet M (RHF → RHF) and the
//!   triplet `M_T` (RHF → UHF), one mode, one solve's tenants; at an open
//!   shell ROHF's `M_RO` ([`OrbitalHessian::open`], ROHF → ROHF) and UHF's
//!   `M_U` at the ROHF orbitals ([`OrbitalHessian::external`], ROHF →
//!   UHF), each in its own ([`mode`]).
//! - **The preconditioner** `(ε_a − ε_i)⁻¹` of the mode's gaps
//!   ([`crate::gaps()`], [`crate::open_gaps`], [`crate::external_gaps`]),
//!   a pair at or under [`fb_orbital_opt::DENOMINATOR_FLOOR`] unscaled;
//!   **the start** [`fb_orbital_opt::follow::davidson_start`]'s block.
//! - **The stop**: each residual at or under the tolerance, or the lowest
//!   Ritz value under `−tolerance`, which decides the verdict at once.
//! - **The product in blocks of the pass's width**, `w` densities a pass,
//!   one a column and two at an open shell.
//!
//! **Its layout** ([`layout`]) is beside it, one for a caller's budget and
//! its lease's carving ([`Layout::carve`]): on gpu0 the product's left
//! factors, `G C_o` blocks and sums at the pass's width, at an open shell
//! the spin Fock matrices, and each mode's gaps and preconditioner with
//! their pinned end, Ritz vectors and Davidson at a subspace of
//! [`default_subspace`]. The `stability` step of `fb-steps` declares it in its
//! `mem_budget`, carves its lease, calls [`check`] and says the verdict.

#![forbid(unsafe_code)]

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Layout as Spans, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, JkSum};
use fb_recipes::davidson::{Davidson, Eigensolver, Start, default_subspace};

use crate::{Fit, GPU0, Occupations, OpenOrbitals, OrbitalHessian, SpinFock};

/// The check's stopping rule and roots (`[scf.stability]`'s `roots`,
/// `tolerance` and `max_iterations`).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The lowest eigenvalues each kind reports.
    pub roots: usize,
    /// The bar on each residual, and `−tolerance` the early exit's.
    pub tolerance: f64,
    /// The Davidson iterations before a check is an error.
    pub max_iterations: usize,
}

/// A value for each kind of check.
#[derive(Clone, Copy, Debug)]
pub struct Kinds<T> {
    /// The singlet's.
    pub singlet: T,
    /// The triplet's.
    pub triplet: T,
}

/// The mode a kind's check takes and its order, at `occ`.
///
/// For the triplet at an
/// open shell (ROHF → UHF) they are 1 and UHF's rotations, each spin's
/// closed-shell count, else 0 and [`OrbitalHessian::rotations`].
#[must_use]
pub fn mode(occ: Occupations, triplet: bool) -> (usize, usize) {
    let (n, a, o) = (occ.n, occ.alpha, occ.beta);
    let rotations = |alpha, beta| OrbitalHessian::rotations(Occupations { n, alpha, beta });
    if triplet && a > o {
        (1, rotations(a, a) + rotations(o, o))
    } else {
        (0, rotations(a, o))
    }
}

/// The check's scratch on gpu0 ([`layout`]).
pub struct Layout {
    /// Every device tenant.
    pub device: Spans,
    /// Every pinned tenant.
    pub pinned: Spans,
    /// The pass's width, densities.
    w: usize,
    /// The product's left factors and `G C_o` blocks, `n_ao n_occ w` each,
    /// and its sums, `n_ao²` each.
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    /// At an open shell, the spin Fock matrices in the MO basis, `n²`
    /// each.
    fock: Option<(Span<f64>, Span<f64>)>,
    /// Each mode's solve ([`mode`]), the closed shell's or ROHF's then
    /// the external one's, when a kind checked is in it.
    solves: [Option<Solve>; 2],
}

/// One mode's solve at its order, the rotations: the diagonal's gaps and
/// their floored inverse, side by side, and their host end, the Ritz
/// vectors, the order × the Davidson's block
/// ([`fb_orbital_opt::follow::davidson_block`]), and the Davidson.
struct Solve {
    constants: Span<f64>,
    h_constants: Span<f64>,
    vectors: Span<f64>,
    davidson: Davidson,
}

/// The layout at `occ`, the `kinds` checked, `roots` pairs and passes of
/// `w` densities.
///
/// `lwork` is syevd's work at an order on gpu0, asked for
/// the Davidson's at a subspace above 64.
///
/// # Errors
/// `lwork`'s failure.
pub fn layout(
    occ: Occupations,
    kinds: Kinds<bool>,
    roots: usize,
    w: usize,
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Layout> {
    let (n, a, o) = (occ.n, occ.alpha, occ.beta);
    let (mut device, mut pinned) = (Spans::new(), Spans::new());
    let (left, half) = (device.span(n * a * w), device.span(n * a * w));
    let sums = (0..w).map(|_| device.span(n * n)).collect();
    let fock = (a > o).then(|| (device.span(n * n), device.span(n * n)));
    let mut solves = [None, None];
    for (wanted, triplet) in [(kinds.singlet, false), (kinds.triplet, true)] {
        let (m, vo) = mode(occ, triplet);
        if !wanted || solves[m].is_some() {
            continue;
        }
        let (constants, h_constants) = (device.span(2 * vo), pinned.span(2 * vo));
        let block = fb_orbital_opt::follow::davidson_block(vo, roots);
        let vectors = device.span(vo * block);
        let s = default_subspace(roots, vo);
        let davidson = Davidson::new(&mut device, &mut pinned, vo, block, s, &mut lwork)?;
        solves[m] = Some(Solve {
            constants,
            h_constants,
            vectors,
            davidson,
        });
    }
    Ok(Layout {
        device,
        pinned,
        w,
        left,
        half,
        sums,
        fock,
        solves,
    })
}

impl Layout {
    /// Every tenant on gpu0, carved from `scratch`.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Carved<'l> {
        let dev = |span| scratch.device(GPU0, span);
        Carved {
            w: self.w,
            left: dev(self.left),
            half: dev(self.half),
            sums: self.sums.into_iter().map(dev).collect(),
            fock: self.fock.map(|(a, b)| (dev(a), dev(b))),
            solves: self.solves.map(|solve| {
                solve.map(|s| Carving {
                    constants: dev(s.constants),
                    h_constants: scratch.pinned(GPU0, s.h_constants),
                    vectors: dev(s.vectors),
                    davidson: s.davidson.carve(scratch),
                })
            }),
        }
    }
}

/// The check's tenants on gpu0, carved once ([`Layout::carve`]).
pub struct Carved<'l> {
    w: usize,
    left: DeviceScratch<'l, f64>,
    half: DeviceScratch<'l, f64>,
    sums: Vec<DeviceScratch<'l, f64>>,
    fock: Option<(DeviceScratch<'l, f64>, DeviceScratch<'l, f64>)>,
    solves: [Option<Carving<'l>>; 2],
}

/// One mode's solve's tenants, carved.
struct Carving<'l> {
    constants: DeviceScratch<'l, f64>,
    h_constants: PinnedScratch<'l, f64>,
    vectors: DeviceScratch<'l, f64>,
    davidson: Eigensolver<'l>,
}

/// One kind's results, `roots` each, which [`check`] fills.
pub struct Roots<'a> {
    /// Its eigenvalues.
    pub eigenvalues: &'a mut [f64],
    /// Their residuals.
    pub residuals: &'a mut [f64],
}

/// The SCF's solution [`check`] tests.
pub struct Reference<'a, C, R> {
    /// Its occupations.
    pub occ: Occupations,
    /// The orbital energies.
    pub eps: &'a [f64],
    /// The orbitals on gpu0, `n × n` column-major, occupied first.
    pub c: &'a C,
    /// At an open shell, the SCF's Roothaan matrix on gpu0.
    pub roothaan: Option<&'a R>,
}

/// Each kind's check asked for in `roots` (the module doc), returning
/// each kind's Davidson iterations and J/K calls.
///
/// The solution `at` is checked through `fit`'s J/K calls, every GPU's
/// under `held`, in `carved` ([`layout`]'s, of these kinds and
/// `options.roots`); `weights` holds the pass's J/K weights, `2 w²`. Each
/// kind's Davidson iterations and J/K calls, the singlet's first, 0 for a
/// kind not checked.
///
/// # Errors
/// The manager's calls' and the copies' failures; the Davidson's
/// `MaxIterationsExceeded` after `options.max_iterations` iterations and
/// its `Numerical` when it stagnates or its syevd reports a flag, each
/// naming the step; `Unsupported` at an open shell with no Roothaan
/// matrix.
pub fn check(
    held: &mut Held<'_>,
    fit: Fit<'_>,
    at: Reference<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    carved: Carved<'_>,
    weights: &mut [f64],
    options: &Options,
    roots: Kinds<Option<Roots<'_>>>,
) -> Result<[(usize, usize); 2]> {
    let (manager, occ, c) = (fit.manager, at.occ, at.c);
    let (n, a, o) = (occ.n, occ.alpha, occ.beta);
    let Carved {
        w,
        mut left,
        mut half,
        mut sums,
        mut fock,
        solves: carvings,
    } = carved;
    let (k, per) = (options.roots, 1 + usize::from(a > o));
    let jk = &mut |held: &mut Held<'_>, d: (&[Density<'_>], bool), sums: &mut [JkSum<'_, '_>]| {
        manager.build_jk(fit.dims, fit.basis, held, d, sums)
    };
    let (c_o, c_v) = (part(c, 0, n * a), part(c, n * a, n * (n - a)));
    let mut solves = readied(held, carvings, n, a, o, at.eps, k)?;

    let mut passes = manager.passes();
    if let Some((fa, fb)) = &mut fock {
        reference_fock(held, jk, &at, fa, fb, &mut sums)?;
    }
    let _davidson = scope!(info, "davidson");
    let mut records = [(0, 0); 2];
    for (triplet, roots) in [(false, roots.singlet), (true, roots.triplet)] {
        let Some(Roots {
            eigenvalues,
            residuals,
        }) = roots
        else {
            continue;
        };
        let Some(Ready {
            vo,
            constants,
            start,
            vectors,
            solver,
        }) = &mut solves[mode(occ, triplet).0]
        else {
            continue;
        };
        let (vo, gap, prec) = (*vo, part(constants, 0, *vo), part(constants, *vo, *vo));
        let hessian = if let Some((fa, fb)) = &fock {
            OrbitalHessian::open_weights(weights, w);
            let (fa, fb) = (part(fa, 0, n * n), part(fb, 0, n * n));
            let c_sv = part(c, n * o, n * (n - o));
            let mode = if triplet {
                OrbitalHessian::external
            } else {
                OrbitalHessian::open
            };
            mode(occ, OpenOrbitals { c_o, c_v, c_sv }, fa, fb, weights)
        } else {
            if triplet {
                OrbitalHessian::triplet_weights(weights, w);
            } else {
                OrbitalHessian::weights(weights, w);
            }
            OrbitalHessian::new((n, o), (c_o, c_v), gap, weights)
        };
        let iterations = solver.solve(
            held,
            if triplet {
                "stability (triplet)"
            } else {
                "stability"
            },
            &prec,
            Start::Units(&start.0, start.1),
            (
                options.tolerance,
                options.max_iterations,
                -options.tolerance,
            ),
            (eigenvalues, residuals),
            vectors,
            |held, input, output| {
                let m = input.len() / vo;
                for c0 in (0..m).step_by(w / per) {
                    let mc = (w / per).min(m - c0);
                    hessian.apply(
                        held,
                        jk,
                        (&mut left, &mut half, &mut sums),
                        (&part(input, c0 * vo, mc * vo), mc),
                        &mut part_mut(output, c0 * vo, mc * vo),
                    )?;
                }
                Ok(())
            },
        )?;
        records[usize::from(triplet)] = (iterations, manager.passes() - passes);
        passes = manager.passes();
    }
    Ok(records)
}

/// An open shell's spin Fock matrices into `fa` and `fb`
/// ([`OrbitalHessian::spin_fock`]), through the first two of `sums`.
///
/// # Errors
/// `Unsupported` where the SCF left no Roothaan matrix;
/// [`OrbitalHessian::spin_fock`]'s.
fn reference_fock<'t, F>(
    held: &mut Held<'_>,
    jk: &mut F,
    at: &Reference<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    fa: &mut DeviceScratch<'t, f64>,
    fb: &mut DeviceScratch<'t, f64>,
    sums: &mut [DeviceScratch<'t, f64>],
) -> Result<()>
where
    F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Result<()>,
{
    let Some(roothaan) = at.roothaan else {
        return Err(Error::unsupported(
            "stability: an open shell's SCF left no Roothaan matrix",
        ));
    };
    let (delta, t) = sums.split_at_mut(1);
    let into = SpinFock {
        fa,
        fb,
        delta: &mut delta[0],
        t: &mut t[0],
    };
    OrbitalHessian::spin_fock(held, jk, at.occ, at.c, roothaan, into)
}

/// One mode's solve made ready for its Davidson: its order, its diagonal
/// and floored inverse on the device, the start, the Ritz vectors' tenant
/// and the solver.
struct Ready<'l> {
    vo: usize,
    constants: DeviceScratch<'l, f64>,
    /// [`fb_orbital_opt::follow::davidson_start`]'s unit block and scale.
    start: (Vec<usize>, Option<f64>),
    vectors: DeviceScratch<'l, f64>,
    solver: Eigensolver<'l>,
}

/// Each mode's diagonal and its start, at `n` orbitals of which `a` alpha
/// and `o` beta occupied, the orbital energies `eps` and `k` roots.
///
/// The diagonal and its floored inverse are uploaded once from a tenant
/// nothing rewrites, so the `Pending` is dropped (the bytes stay carved to
/// the step-end sync); the start is the unit block
/// ([`fb_orbital_opt::follow::davidson_start`]).
///
/// # Errors
/// The upload's enqueue's failure.
fn readied<'l>(
    held: &mut Held<'_>,
    carvings: [Option<Carving<'l>>; 2],
    n: usize,
    a: usize,
    o: usize,
    eps: &[f64],
    k: usize,
) -> Result<[Option<Ready<'l>>; 2]> {
    let open = a > o;
    let mut solves = [None, None];
    for (m, carving) in carvings.into_iter().enumerate() {
        let Some(Carving {
            mut constants,
            mut h_constants,
            vectors,
            davidson,
        }) = carving
        else {
            continue;
        };
        let occ = Occupations {
            n,
            alpha: a,
            beta: o,
        };
        let vo = mode(occ, m == 1).1;
        let (gaps, inverse) = h_constants.split_at_mut(vo);
        let (e, diagonal) = (&eps[..n], (&mut *gaps, &mut *inverse));
        match (m, open) {
            (1, _) => crate::external_gaps(e, (a, o), diagonal),
            (_, true) => crate::open_gaps(e, (a, o), diagonal),
            _ => crate::gaps(e, o, diagonal),
        }
        let start = fb_orbital_opt::follow::davidson_start(gaps, inverse, k);
        drop(
            held.gpu(GPU0)
                .stream()
                .upload(&mut constants, h_constants)?,
        );
        solves[m] = Some(Ready {
            vo,
            constants,
            start,
            vectors,
            solver: davidson,
        });
    }
    Ok(solves)
}
