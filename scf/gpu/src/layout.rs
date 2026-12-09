//! The loop's one layout on gpu0, and its pinned ends, at its dims and
//! options: the step's `mem_budget` declares its bytes, and its body
//! carves the loop from it ([`Loop::carve`](crate::Loop::carve)).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};

use crate::Options;
use crate::diis::ring;
use crate::open::OpenSpans;
use crate::orbital_hessian::HessianSpans;
use fb_orbital_opt::follow::FollowSpans;
use fb_orbital_opt::gdm::GdmSpans;
use fb_orbital_opt::trah::TrahSpans;

/// The loop's one layout on gpu0, and its pinned ends ([`layout`]). The
/// pinned layout opens with the caller's bytes (`staged`), then what gpu0
/// uploads from, an open shell's identity; the rest is the host's reads.
pub struct ScfLayout {
    /// gpu0's device scratch the loop is carved from, bytes.
    pub device_bytes: usize,
    /// gpu0's pinned scratch the loop is carved from, bytes.
    pub pinned_bytes: usize,
    /// The AOs, and the alpha and beta electrons.
    pub(crate) dims: (usize, usize, usize),
    /// What the loop is run with.
    pub(crate) options: Options,
    pub(crate) j: Span<f64>,
    pub(crate) k: Span<f64>,
    pub(crate) f: Span<f64>,
    pub(crate) f_star: Span<f64>,
    pub(crate) f_ortho: Span<f64>,
    pub(crate) error: Span<f64>,
    pub(crate) t1: Span<f64>,
    pub(crate) t2: Span<f64>,
    pub(crate) scalars: Span<f64>,
    pub(crate) info: Span<i32>,
    pub(crate) iterates: Span<f64>,
    pub(crate) residuals: Span<f64>,
    pub(crate) gram: Span<f64>,
    pub(crate) coefficients: Span<f64>,
    pub(crate) singular: Span<i32>,
    /// With EDIIS, the ring's energy half.
    pub(crate) energy: Option<EnergySpans>,
    pub(crate) work: Span<f64>,
    /// The host's reads.
    pub(crate) host: HostEnds,
    pub(crate) open: Option<OpenSpans>,
    /// With `[scf] algorithm` other than `"diis"` or with `[scf]
    /// follow_instability`, GDM's: the follow rotates by GDM's rotation.
    pub(crate) gdm: Option<GdmSpans>,
    /// With `[scf] follow_instability`, the Davidson's, and the orbital
    /// Hessian's product and its diagonal, formed on the host.
    pub(crate) follow: Option<(FollowSpans, HessianSpans)>,
    /// With `[scf] algorithm = "trah"` or `"diis+trah"`, the augmented
    /// Hessian's Davidson, and the orbital Hessian's product and its
    /// diagonal and preconditioner, formed on gpu0.
    pub(crate) trah: Option<(TrahSpans, HessianSpans)>,
}

/// The loop's host ends on gpu0's pinned scratch: the turn's reads, the
/// guess's eigenvalues, and the published (or loaded) C, ε, D and the
/// open block's flag.
pub(crate) struct HostEnds {
    pub(crate) h_scalars: Span<f64>,
    pub(crate) h_info: Span<i32>,
    pub(crate) h_singular: Span<i32>,
    pub(crate) h_c: Span<f64>,
    pub(crate) h_epsilon: Span<f64>,
    pub(crate) h_d: Span<f64>,
    pub(crate) h_w: Span<f64>,
    pub(crate) h_open_info: Span<i32>,
}

/// The tenants of the DIIS ring's energy half
/// ([`EnergyRing`](fb_recipes::diis::EnergyRing)).
pub(crate) struct EnergySpans {
    pub(crate) densities: Span<f64>,
    /// An open shell's spin Fock matrices.
    pub(crate) spin_focks: Option<Span<f64>>,
    pub(crate) energies: Span<f64>,
    pub(crate) traces: Span<f64>,
    pub(crate) coefficients: Span<f64>,
    pub(crate) model: Span<f64>,
}

/// The layout at `n` AOs and the occupations `(n_alpha, n_beta)` under
/// `options`: a DIIS ring of `[scf] diis_history`, with EDIIS its energy
/// half (an open shell's both spins' densities and Fock matrices), syevd's
/// work buffer for every eigensolve of the loop, at `n` and, for an open
/// shell, at its `n_alpha - n_beta` singly occupied orbitals, each order's
/// doubles asked of `lwork` (gpu0's query, or a dry budget's), and, for an
/// open shell, the open tenants after the closed shell's; the pinned
/// tenants after the first `staged` bytes, which are the caller's (the
/// step's staging of its files, which its load carves beside the loop's);
/// with `[scf] algorithm` other than `"diis"`, GDM's tenants, its
/// eigensolves' orders in the work buffer's; with `[scf]
/// follow_instability`, GDM's tenants too and the follow's, the Davidson's
/// vectors at `[scf.stability] roots` (above a subspace of 64 its own syevd
/// work buffer, asked of `lwork` too) and the Hessian product's at its
/// pass width, with its diagonal and the diagonal's host ends; with
/// `"trah"` or `"diis+trah"`, GDM's (TRAH rotates by them) and TRAH's, the
/// augmented Hessian's Davidson at one root over the `n_vir n_occ`
/// rotations and the product's at a pass of one density, with its
/// diagonal, the gaps and their floored inverse.
///
/// # Errors
/// `Unsupported` for an `n²` past the BLAS's `i32`, for an open shell's
/// EDIIS column, `2n²`, past it, for GDM, TRAH or the follow at an open
/// shell, for a minimiser or the follow with no occupied or no virtual
/// orbital, and for GDM's history or the follow's subspace past the `i32`;
/// `lwork`'s failure.
pub fn layout(
    n: usize,
    (n_alpha, n_beta): (usize, usize),
    options: &Options,
    staged: usize,
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<ScfLayout> {
    if n.checked_mul(n).is_none_or(|n2| i32::try_from(n2).is_err()) {
        return Err(Error::unsupported(format!(
            "scf: {n} AOs, whose n² is past the BLAS's i32"
        )));
    }
    let (cap, ediis) = ring(options);
    let open = (n_alpha > n_beta).then(|| n_alpha - n_beta);
    let gdm = options.algorithm.minimises() || options.follow.is_some();
    if gdm && open.is_some() {
        return Err(Error::unsupported(format!(
            "scf: GDM, TRAH and [scf] follow_instability are the closed shell's, and {n_alpha} \
             alpha electrons are not {n_beta} beta"
        )));
    }
    if open.is_some() && ediis && n * n > i32::MAX as usize / 2 {
        return Err(Error::unsupported(format!(
            "scf: {n} AOs, whose 2n², an open shell's EDIIS column, is past the BLAS's i32"
        )));
    }
    // One work buffer for every eigensolve: the loop's at n, and an open
    // shell's published orbitals' at its width.
    // With GDM, its eigensolves' too, of F's occupied and virtual blocks
    // and of the rotation's generator.
    let blocks = gdm.then_some([n_beta, n - n_beta]).into_iter().flatten();
    let work = std::iter::once(n)
        .chain(open)
        .chain(blocks)
        .try_fold(0, |w, order| Ok::<_, Error>(w.max(lwork(order)?)))?;
    let n2 = n * n;
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    // The caller's bytes, never carved here.
    pin.span::<u8>(staged);
    let h_identity = open.map(|_| pin.span(n2));
    // One spin's densities, or both spins' with their Fock matrices.
    let spins = if open.is_some() { 2 } else { 1 };
    Ok(ScfLayout {
        dims: (n, n_alpha, n_beta),
        options: *options,
        j: dev.span(n2),
        k: dev.span(n2),
        f: dev.span(n2),
        f_star: dev.span(n2),
        f_ortho: dev.span(n2),
        error: dev.span(n2),
        t1: dev.span(n2),
        t2: dev.span(n2),
        scalars: dev.span(2),
        info: dev.span(1),
        iterates: dev.span(n2 * cap),
        residuals: dev.span(n2 * cap),
        gram: dev.span(cap * cap),
        coefficients: dev.span(cap),
        singular: dev.span(1),
        energy: ediis.then(|| EnergySpans {
            densities: dev.span(spins * n2 * cap),
            spin_focks: open.map(|_| dev.span(spins * n2 * cap)),
            energies: dev.span(cap),
            traces: dev.span(cap * cap),
            coefficients: dev.span(cap),
            model: dev.span(1),
        }),
        work: dev.span(work),
        host: HostEnds {
            h_scalars: pin.span(2),
            h_info: pin.span(1),
            h_singular: pin.span(1),
            h_c: pin.span(n2),
            h_epsilon: pin.span(n),
            h_d: pin.span(n2),
            h_w: pin.span(n),
            h_open_info: pin.span(1),
        },
        open: (open.zip(h_identity)).map(|(m, h)| OpenSpans::new(&mut dev, h, n, m)),
        gdm: match gdm {
            true => Some(GdmSpans::new(&mut dev, &mut pin, n, n_beta)?),
            false => None,
        },
        // Each product's spans after its solver's, which refused a pass's
        // extents past the i32.
        follow: match options.follow {
            Some(f) => {
                let spans = FollowSpans::new(&mut dev, &mut pin, (n, n_beta), f, &mut lwork)?;
                let product = HessianSpans::new(&mut dev, &mut pin, (n, n_beta), f.width, true);
                Some((spans, product))
            }
            None => None,
        },
        trah: match options.algorithm.trah() {
            true => {
                // Its variables, the rotations: GDM's spans, laid out
                // first, refused none.
                let pairs = (n - n_beta) * n_beta;
                let spans = TrahSpans::new(&mut dev, &mut pin, pairs, &mut lwork)?;
                let product = HessianSpans::new(&mut dev, &mut pin, (n, n_beta), 1, false);
                Some((spans, product))
            }
            false => None,
        },
        device_bytes: dev.bytes(),
        pinned_bytes: pin.bytes(),
    })
}
