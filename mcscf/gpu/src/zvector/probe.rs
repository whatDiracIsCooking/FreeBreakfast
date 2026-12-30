//! Probes H̃'s curvature with one column, the check both solves run, and builds the
//! preconditioner `1 / diag(H)` they share.

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::Solver;

use super::{DIAGONAL_FLOOR, GPU0, MAX_PRODUCTS};
use crate::home;
use crate::relaxed_hessian::RelaxedHessian;

/// The probe's Rayleigh quotient at or under this share of max diag(H)
/// calls H̃ singular: each product's CI response leaves H̃ known to about
/// 1e-8 of ‖H‖ ≥ max diag(H) (`cpp-final:src/hessian`, "A
/// singular H̃").
const PROBE_BAR: f64 = 1e-8;
/// The probe's seed: s is the same on every run.
const PROBE_SEED: u64 = 978;
/// The probe column's stop: its residual at or under this over `√n`, n
/// the pairs, of its unit s (`block`'s "The block solve", 2.). From
/// zero, PCG's residual is orthogonal to the space its iterate lies in,
/// so `u_kᵀ H̃ u_k = −u_kᵀ s` and ρ_k is a Rayleigh quotient of H̃ at
/// every iterate, at least λ_min(H̃). It comes down to λ_min only once
/// u_k holds the near-null direction v, whose coefficient in s is about
/// `1 / √n` for a random unit s: with the residual within 1e-2 of that,
/// u_k's part along v is within about 1e-2 of the solution's, and ρ_k
/// within about that share of the converged one, ample against a bar at
/// 1e-8 of max diag(H).
const PROBE_RESIDUAL: f64 = 1e-2;
/// The probe column's CI response inside each product of H̃, relative to
/// each right-hand side ([`RelaxedHessian::response_tolerance`]'s
/// sense), where H̃'s own is tighter. A response solved to τ of its
/// right-hand side leaves each product H̃'s within about τ ‖H‖, so ρ, a
/// Rayleigh quotient of the products, within about τ ‖H‖ of H̃'s; the bar
/// is 1e-8 of max diag(H) ≤ ‖H‖ because that is what the default
/// response, 1e-8, resolves ([`PROBE_BAR`]). At τ = 1e-8 ρ is known to
/// the bar's own resolution, and a tighter τ (the Z-vector's 1e-2 of its
/// tolerance, 1e-10 at the floor) buys digits of ρ no decision reads.
/// The solve's own stop, 1e-2 / √n of a unit s, is far above that error.
const PROBE_RESPONSE: f64 = 1e-8;

/// The probe's fixed unit right-hand side over `n` pairs, into `into`:
/// splitmix64's uniform numbers in [−1, 1), normalized.
fn probe(into: &mut [f64]) {
    let mut state = PROBE_SEED;
    for v in into.iter_mut() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // The top 53 bits as a double in [0, 1), then [−1, 1).
        *v = 2.0 * ((z >> 11) as f64 / (1_u64 << 53) as f64) - 1.0;
    }
    let norm = into.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in into.iter_mut() {
        *v /= norm;
    }
}

/// Holds the probe column's tenants: −s's place, the preconditioner, u's
/// place, s on the host over the pairs, and the reads' host end.
pub(super) struct Column<'t, 'a> {
    pub(super) minus: PartMut<'t, f64>,
    pub(super) inverse: &'t DeviceScratch<'a, f64>,
    pub(super) u: PartMut<'t, f64>,
    pub(super) s: &'t mut [f64],
    pub(super) h_io: &'t mut Option<PinnedScratch<'a, f64>>,
}

/// The probe column (`block`'s "The block solve", 2.), the one check
/// of H̃'s curvature both solves run: H̃ u = −s for [`probe`]'s s over
/// `column`'s `s.len()` pairs, by `solver` on `relaxed` from zero,
/// preconditioned by its `inverse`, to the looser of [`PROBE_RESIDUAL`]
/// over `√n` and `tolerance`, each product's CI response at
/// [`PROBE_RESPONSE`] or H̃'s own stop if looser, −s in its `minus` and u in
/// its `u`, the reads through its `h_io`; ρ = −u·s / u·u back, over
/// `diagonal` H's over the pairs, its products said at debug and ρ left on
/// `relaxed`; with ρ already there, that ρ back and no product.
///
/// # Errors
/// `Divergence` for a singular or saddle H̃: ρ at or under 1e-8 of max
/// diag(H), or the solve meeting a direction H̃ is not positive along
/// (naming its `p·Ap` and column) or 200 products; a product's, an
/// enqueue's or a read's failure.
///
/// # Panics
/// If an earlier read through `column`'s `h_io` failed, which took the
/// host end with it.
pub(super) fn probe_column(
    solver: &mut Solver<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    column: Column<'_, '_>,
    diagonal: &[f64],
    tolerance: f64,
) -> Result<f64> {
    let Column {
        mut minus,
        inverse,
        mut u,
        s,
        h_io,
    } = column;
    let (minus, u) = (&mut minus, &mut u);
    let n = s.len();
    // H̃ probed once already: the same solve on the same operator.
    if let Some(rho) = relaxed.rho {
        log::debug!("H̃'s probe column: ρ {rho:.3e} reused, no products");
        return Ok(rho);
    }
    probe(s);
    // The probe's first product harvests the response's deflation
    // ("Deflation").
    relaxed.deflate();
    let gpu = held.gpu(GPU0);
    let mut host = home(h_io, "probe column's reads");
    for (to, v) in host.iter_mut().zip(s.iter()) {
        *to = -v;
    }
    host = turn_read!(gpu.stream().upload(&mut part_mut(minus, 0, n), host)?)?;
    *h_io = Some(host);
    let singular = |e: Error| match e.kind {
        ErrorKind::Divergence | ErrorKind::MaxIterationsExceeded => Error::divergence(format!(
            "mcscf: the CI-relaxed Hessian H̃ is singular or not positive, a saddle of the \
             averaged energy: {}",
            e.message
        )),
        _ => e,
    };
    let stop = (PROBE_RESIDUAL / (n as f64).sqrt()).max(tolerance);
    // The products' CI response at the bar's resolution, H̃'s own back after.
    let response = relaxed.tolerance;
    relaxed.tolerance = response.max(PROBE_RESPONSE);
    let solved = solver.solve(
        held,
        "H̃'s probe column",
        (&part(minus, 0, n), inverse),
        &mut part_mut(u, 0, n),
        (stop, MAX_PRODUCTS, false),
        &mut [0.0],
        relaxed,
    );
    relaxed.tolerance = response;
    let (sweeps, _) = solved.map_err(singular)?;
    let gpu = held.gpu(GPU0);
    let host = home(h_io, "probe column's reads");
    let host = turn_read!(gpu.stream().download(host, &part(u, 0, n))?)?;
    let (us, uu) = (host[..n].iter().zip(s.iter()))
        .fold((0.0, 0.0), |(us, uu), (u, s)| (us + u * s, uu + u * u));
    *h_io = Some(host);
    let rho = -us / uu;
    let bar = PROBE_BAR * diagonal[..n].iter().fold(0.0_f64, |l, d| l.max(*d));
    if rho.is_nan() || rho <= bar {
        return Err(Error::divergence(format!(
            "mcscf: the CI-relaxed Hessian H̃ is singular: the probe column's Rayleigh quotient \
             {rho:.3e} is not above the bar {bar:.3e}, 1e-8 of max diag(H)"
        )));
    }
    log::debug!(
        "H̃'s probe column: ρ {rho:.3e} over the bar {bar:.3e} after {} products, its stop \
         {stop:.1e}",
        sweeps + 1
    );
    relaxed.rho = Some(rho);
    Ok(rho)
}

/// The preconditioner `1 / diag(H)` (a pair under 1e-8 left unscaled)
/// from `diagonal` into `inverse`, through the host end `h_io`.
///
/// # Errors
/// The upload's failure.
///
/// # Panics
/// If an earlier read through `h_io` failed, which took the host end
/// with it.
pub(super) fn precondition(
    held: &mut Held<'_>,
    inverse: &mut DeviceScratch<'_, f64>,
    h_io: &mut Option<PinnedScratch<'_, f64>>,
    diagonal: &[f64],
) -> Status {
    let mut host = home(h_io, "preconditioner's upload");
    for (to, d) in host.iter_mut().zip(diagonal) {
        *to = if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 };
    }
    *h_io = Some(turn_read!(held.gpu(GPU0).stream().upload(inverse, host)?)?);
    Ok(())
}
