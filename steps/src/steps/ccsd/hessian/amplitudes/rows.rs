//! A coordinate's row of `ccsd_hessian_amplitudes`' part and its stacks
//! (`docs/ccsd_hessian.md`, "The Hessian"), from its first-order
//! densities on the host: the fit of its two stores, pass two over the
//! first, the one-electron term at its AO D^(x), the metric's at Ω^(x),
//! and Y^(x) and K^x.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::df_gradient::two_electron_term;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

use super::host::{back, product, to_store, unpack};

/// What every coordinate's row reads beside the manager: the bases, `M¹`
/// by aux shell pair (`hessian_shell`'s), the nuclei's charges, C on gpu0
/// and on the host, the core Hamiltonian h in the orbitals, the MO store
/// and the relaxed `Γ3_rel` in aux rows.
pub(super) struct Constants<'a> {
    pub(super) bases: (&'a BasisSet, &'a BasisSet),
    pub(super) metric_first: &'a [f64],
    pub(super) charges: &'a [PointCharge],
    pub(super) c: (Part<'a, f64>, &'a [f64]),
    pub(super) h: &'a [f64],
    pub(super) store: [&'a [f64]; 3],
    pub(super) g3_rel: &'a [f64],
}

/// The coordinate's densities on the host, as `fb_cc::ccsd::hessian::store`
/// leaves them: D^(x), `n_mo × n_mo` row-major, Γ3^(x) (left S^(x)) and
/// `Γ3_rel[β^x]` in aux rows; and the slabs the row is formed in: the two
/// stores in the store's layout and their partner B, the term and the two
/// weights (left Ω^(x) in the first).
pub(super) struct Coordinate<'a> {
    pub(super) d_x: &'a [f64],
    pub(super) g3_x: &'a mut [f64],
    pub(super) g3_beta: &'a [f64],
    pub(super) stores: &'a mut [f64],
    pub(super) partner: &'a [f64],
    pub(super) three_center: &'a mut [f64],
    pub(super) w: &'a mut [f64],
}

/// Row x of `Kᵃ` into `row`, `3 n_atom`, and the stacks Y^(x) and K^x into
/// `stacks`, `n_mo × n_mo` row-major each, at `(n_occ, n, q)` the MO
/// store's occupied orbitals, the orbitals and the aux functions:
///
/// ```text
/// S^(x) = Γ3^(x) + ½ Γ3_rel[β^x]
/// Kᵃ_xy = Σ D^(x) h^[y] + Σ (L⁻ᵀ S^(x))·T^[y] + Σ M^y·Ω^(x)
/// Ω^(x) = W[−½ S^(x), B] + W[−¼ Γ3_rel[β^x], B]
/// Y^(x) = h D^(x) + Σ_Q B_Q S^(x)_Q        K^x = Σ_Q B_Q U^x Γ3_rel,Q
/// ```
///
/// the two stores one fit against one partner, each its own weight
/// ([`EriManager::fit`]), and pass two over the first alone, the scale −1
/// at C on both sides ([`EriManager::three_center`]), each with its
/// scratch of the step's lease, carved by the first coordinate's.
/// U^x is column-major; `a`, `b` and `ao` are `n_mo²` working squares.
///
/// # Errors
/// The manager's failure.
#[expect(
    clippy::too_many_arguments,
    reason = "a coordinate's manager, scratch, constants, densities and results"
)]
pub(super) fn coordinate(
    manager: &EriManager,
    (eri, pool): (&EriDims, &HostPool),
    held: &mut Held<'_>,
    (fit, pass): (&mut ResidentScratch<'_>, &mut ResidentScratch<'_>),
    k: &Constants<'_>,
    (n_occ, n, q): (usize, usize, usize),
    (u, x): (&[f64], Coordinate<'_>),
    (row, [y, k_x]): (&mut [f64], [&mut [f64]; 2]),
    [a, b, ao]: [&mut [f64]; 3],
) -> Status {
    let (n2, blk) = (n * n, q * n * n);
    let stage = scope!("store");
    for (s, g) in x.g3_x.iter_mut().zip(x.g3_beta) {
        *s += 0.5 * g;
    }
    let (first, second) = x.stores.split_at_mut(blk);
    to_store(x.g3_x, (q, n), -0.5, first);
    to_store(x.g3_beta, (q, n), -0.25, second);
    drop(stage);
    manager.fit(
        eri,
        held,
        fit,
        usize::MAX,
        (None, x.stores),
        (None, x.partner),
        x.w,
    )?;
    let (omega, w1) = x.w.split_at_mut(q * q);
    for (o, w) in omega.iter_mut().zip(&*w1) {
        *o += w;
    }
    let (c_device, c) = k.c;
    manager.three_center(
        eri,
        k.bases,
        held,
        pass,
        &[],
        Store::new(&x.stores[..blk], c_device, c_device, -1.0),
        x.three_center,
        None,
    )?;

    let stage = scope!("row");
    back(n, c, x.d_x, a, ao);
    let (basis, aux) = k.bases;
    let (kinetic, potential, two) = pool.install(|| {
        (
            kinetic_gradient(basis, ao),
            potential_en_gradient(basis, k.charges, ao),
            two_electron_term(aux, Some(k.metric_first), x.three_center, omega),
        )
    });
    for (i, r) in row.iter_mut().enumerate() {
        *r = kinetic[i] + potential[i] + two[i];
    }
    drop(stage);

    let _stage = scope!("stacks");
    y.fill(0.0);
    k_x.fill(0.0);
    product(n, (k.h, false), (x.d_x, false), y);
    for aux in 0..q {
        unpack(n_occ, n, k.store, aux, a);
        product(n, (a, false), (&x.g3_x[aux * n2..][..n2], false), y);
        b.fill(0.0);
        product(n, (u, true), (&k.g3_rel[aux * n2..][..n2], false), b);
        product(n, (a, false), (b, false), k_x);
    }
    Ok(())
}

/// The part `Kᵃ + Kᵃᵀ + Q` in `k_a` from the rows `Kᵃ` and Q, and the
/// field's block `Kᵃ_(F_c, x) + Kᵃ_(x, F_c) + t^F_c·ζ^x` in `field` from
/// its rows `Kᵃ_(F_c, x)`, `field` holding the rest, over `coords`
/// coordinates.
pub(super) fn part(
    coords: usize,
    k_a: &mut [f64],
    quadratic: &[f64],
    (field, field_rows): (&mut [f64], &[f64]),
) {
    for x in 0..coords {
        for x2 in 0..x {
            let sum = k_a[x * coords + x2] + k_a[x2 * coords + x];
            (k_a[x * coords + x2], k_a[x2 * coords + x]) = (sum, sum);
        }
        k_a[x * coords + x] *= 2.0;
    }
    for (part, q) in k_a.iter_mut().zip(quadratic) {
        *part += q;
    }
    // The field's block, Kᵃ_(F_c, x) + Kᵃ_(x, F_c) + t^F_c·ζ^x.
    for (c_f, row) in field_rows.chunks_exact(coords).enumerate() {
        for (x, k_fx) in row.iter().enumerate() {
            field[3 * x + c_f] += k_fx;
        }
    }
}
