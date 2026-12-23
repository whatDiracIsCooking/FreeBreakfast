//! The adjoints of the PAO projector and of a fixed-rank domain (#5756):
//! `fb_dlpno_mp2::pao` in reverse, each in closed form.
//!
//! - [`projector_adjoint`]: [`Paos::from_fock`], `(C_occ, S, F_ao) →
//!   (P̃, S̃, F̃)`;
//! - [`domain_adjoint`]: [`Paos::domain_at_rank`], `(S̃_D, F̃_D) → (T, ε)`,
//!   the complete Jacobian transpose. It carries `1/(ε_a − ε_b)`;
//! - [`invariant_domain_adjoint`]: the same map for an energy that does not
//!   change when the domain's quasi-canonical PAOs rotate among
//!   themselves, given the adjoint of their whole Fock block. It has no
//!   `1/(ε_a − ε_b)`, so a domain with degenerate PAO energies is no
//!   special case: the pair stage's route.
//!
//! Each accumulates into its target. `notes/pao.md` has the formulas and
//! what the invariant route asks of its caller.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pao::{Domain, Paos};

/// The gap, relative to the spectrum's largest magnitude, at or below which
/// two eigenvalues an adjoint must divide the difference of are one: at
/// rounding, the quotient is noise.
const GAP_FLOOR: f64 = 1e-12;

/// The adjoints of a [`Paos`]' three matrices, each `nao × nao`: what the
/// pair stage accumulates and [`projector_adjoint`] takes.
#[derive(Clone, Debug)]
pub struct PaosAdjoint {
    /// `P̄̃`.
    pub coefficients: Vec<f64>,
    /// `S̄̃`; what this module adds to it is symmetric.
    pub overlap: Vec<f64>,
    /// `F̄̃`; what this module adds to it is symmetric.
    pub fock: Vec<f64>,
}

impl PaosAdjoint {
    /// Zeros for `nao` PAOs.
    #[must_use]
    pub fn zeros(nao: usize) -> PaosAdjoint {
        PaosAdjoint {
            coefficients: vec![0.0; nao * nao],
            overlap: vec![0.0; nao * nao],
            fock: vec![0.0; nao * nao],
        }
    }
}

/// The adjoints of [`Paos::from_fock`]'s three arguments.
#[derive(Clone, Debug)]
pub struct ReferenceAdjoint {
    /// `C̄_occ`, `nao × n_occupied`: the core's columns, then the
    /// valence's, as `C_occ` holds them.
    pub c_occ: Vec<f64>,
    /// `S̄`, `nao × nao`; what this module adds to it is symmetric.
    pub s: Vec<f64>,
    /// `F̄_ao`, `nao × nao`; what this module adds to it is symmetric.
    pub f_ao: Vec<f64>,
}

impl ReferenceAdjoint {
    /// Zeros for `nao` AOs and `n_occupied` occupied orbitals.
    #[must_use]
    pub fn zeros(nao: usize, n_occupied: usize) -> ReferenceAdjoint {
        ReferenceAdjoint {
            c_occ: vec![0.0; nao * n_occupied],
            s: vec![0.0; nao * nao],
            f_ao: vec![0.0; nao * nao],
        }
    }
}

/// The adjoint of [`Paos::from_fock`]: `paos` is its result at `c_occ`, `s`
/// and `f_ao`, `bar` the adjoint of that result, and the arguments'
/// adjoints accumulate into `out`. `bar`'s overlap and Fock need not be
/// symmetric. `c_occ` is not assumed orthonormal in `s`.
#[debug_requires(eq!(s.len(), paos.nao * paos.nao), "s is nao × nao")]
#[debug_requires(eq!(f_ao.len(), paos.nao * paos.nao), "f_ao is nao × nao")]
#[debug_requires(eq!(c_occ.len(), out.c_occ.len()), "out is for c_occ's orbitals")]
#[debug_requires(eq!(bar.coefficients.len(), paos.nao * paos.nao), "bar is for paos")]
#[debug_requires(eq!(out.s.len(), paos.nao * paos.nao), "out is for paos' AOs")]
pub fn projector_adjoint(
    paos: &Paos,
    s: &[f64],
    c_occ: &[f64],
    f_ao: &[f64],
    bar: &PaosAdjoint,
    out: &mut ReferenceAdjoint,
) {
    let n = paos.nao;
    let nn = (n, n);
    let no = (n, c_occ.len() / n.max(1));
    let p = &paos.coefficients;
    let s_p = matmul(s, nn, false, p, nn, false);
    // S̃ = P̃ᵀ S P̃ and F̃ = P̃ᵀ F P̃, into P̃'s adjoint and the middles'.
    let mut p_bar = bar.coefficients.clone();
    let f_p = matmul(f_ao, nn, false, p, nn, false);
    for (m_p, m_bar, middle_bar) in [
        (&s_p, &bar.overlap, &mut out.s),
        (&f_p, &bar.fock, &mut out.f_ao),
    ] {
        let m_bar = symmetrized(m_bar, n);
        add(&mut p_bar, 2.0, &matmul(m_p, nn, false, &m_bar, nn, false));
        let p_m = matmul(p, nn, false, &m_bar, nn, false);
        let middle = matmul(&p_m, nn, false, p, nn, true);
        add(middle_bar, 1.0, &symmetrized(&middle, n));
    }
    // The normalization p = p₀ (p₀ᵀ S p₀)^{-1/2}, with g = p̄ᵀ p:
    // p̄₀ = (p₀ᵀ S p₀)^{-1/2} (p̄ − g S p), S̄ −= ½ g p pᵀ.
    let s_c = matmul(s, nn, false, c_occ, no, false);
    let mut p_g = p.clone();
    for mu in 0..n {
        let column = mu * n..(mu + 1) * n;
        let g = dot(&p_bar[column.clone()], &p[column.clone()]);
        // p = p₀ N and p₀ᵀ S p₀ = N⁻², so N = pᵀ S p / pᵀ S p₀, and
        // p₀ = e_μ − C (S C)ᵀ_μ needs no second projector.
        let norm = {
            let sp = &s_p[column.clone()];
            let mut overlap = sp[mu];
            for i in 0..no.1 {
                overlap -= s_c[mu + i * n] * dot(sp, &c_occ[i * n..(i + 1) * n]);
            }
            dot(sp, &p[column.clone()]) / overlap
        };
        for (x, sp) in p_bar[column.clone()].iter_mut().zip(&s_p[column.clone()]) {
            *x = norm * (*x - g * sp);
        }
        p_g[column].iter_mut().for_each(|x| *x *= g);
    }
    let shrink = matmul(&p_g, nn, false, p, nn, true);
    add(&mut out.s, -0.5, &symmetrized(&shrink, n));
    // P₀ = 1 − C Cᵀ S.
    add(
        &mut out.c_occ,
        -1.0,
        &matmul(&p_bar, nn, false, &s_c, no, false),
    );
    let p_bar_c = matmul(&p_bar, nn, true, c_occ, no, false);
    add(
        &mut out.c_occ,
        -1.0,
        &matmul(s, nn, false, &p_bar_c, no, false),
    );
    let c_p_bar = matmul(c_occ, no, false, &p_bar_c, no, true);
    add(&mut out.s, -1.0, &symmetrized(&c_p_bar, n));
}

/// The adjoint of [`Paos::domain_at_rank`], complete: from any `T̄`
/// (`transform_bar`, `domain.transform`'s layout) and `ε̄`
/// (`energies_bar`) to the domain block's `S̄̃` and `F̄̃`, accumulated into
/// `out`'s `domain.paos` rows and columns. `domain` is `paos`' own, its
/// rank the frozen one.
///
/// # Errors
///
/// [`Error::numerical`] naming the domain's atoms, `out` untouched, if the
/// overlap eigenvalues on the two sides of the rank, or two of the
/// quasi-canonical energies, are equal to 1e-12 of the largest: the map has
/// no derivative there. Equal energies are what
/// [`invariant_domain_adjoint`] is for.
#[debug_requires(eq!(transform_bar.len(), domain.transform.len()), "one adjoint per element of T")]
#[debug_requires(eq!(energies_bar.len(), domain.len()), "one adjoint per energy")]
#[debug_requires(domain.paos.iter().all(|&mu| lt!(mu, paos.nao)), "the domain is of these PAOs")]
#[debug_requires(eq!(out.overlap.len(), paos.nao * paos.nao), "out is for paos")]
pub fn domain_adjoint(
    paos: &Paos,
    domain: &Domain,
    transform_bar: &[f64],
    energies_bar: &[f64],
    out: &mut PaosAdjoint,
) -> Result<()> {
    let (d, m) = (domain.paos.len(), domain.len());
    let e = &domain.energies;
    let floor = GAP_FLOOR * e.iter().fold(0.0_f64, |x, y| x.max(y.abs()));
    if let Some(a) = (1..m).find(|&a| e[a] - e[a - 1] <= floor) {
        return Err(Error::numerical(format!(
            "{}: its quasi-canonical energies {} and {a}, {:e} and {:e}, are degenerate, so \
             its orbitals have no derivative of their own",
            name(paos, domain),
            a - 1,
            e[a - 1],
            e[a],
        )));
    }
    // The Fock rediagonalization turns column b towards a by
    // dφ_ab / (ε_b − ε_a), φ = Tᵀ F̃_D T: the whole φ's adjoint, at which T
    // may be any orthonormal basis of the span.
    let b = matmul(
        &domain.transform,
        (d, m),
        true,
        transform_bar,
        (d, m),
        false,
    );
    let mut fock_bar = vec![0.0; m * m];
    for q in 0..m {
        for p in 0..m {
            fock_bar[p + q * m] = if p == q {
                energies_bar[p]
            } else {
                0.5 * (b[p + q * m] - b[q + p * m]) / (e[q] - e[p])
            };
        }
    }
    invariant_domain_adjoint(paos, domain, transform_bar, &fock_bar, out).map(|_| ())
}

/// The adjoint of [`Paos::domain_at_rank`] for an energy E(T, φ) of the
/// domain's orthonormal PAOs T and their **whole** Fock block
/// `φ = Tᵀ F̃_D T` that is invariant to a rotation of T's columns with φ
/// rotated along, `E(T W, Wᵀ φ W) = E(T, φ)`: from `T̄` at fixed φ
/// (`transform_bar`) and `φ̄` at fixed T (`fock_bar`, `domain.len()`
/// square, symmetrized here), both taken at `φ = diag(ε)`, to `S̄̃` and
/// `F̄̃`, accumulated as [`domain_adjoint`]'s. Its only denominator is
/// `1/(s_a − s_x)` across the rank.
///
/// Returns how far the two adjoints are from an invariant energy's: the
/// largest element of the antisymmetric part of `Tᵀ (T̄ + 2 F̃_D T φ̄)`,
/// relative to the largest of its two terms. It is zero to rounding when
/// the energy is invariant and `φ̄` whole; what it leaves is an error of
/// the result, so the caller asserts it.
///
/// # Errors
///
/// [`Error::numerical`] naming the domain's atoms, `out` untouched, if the
/// overlap eigenvalues on the two sides of the rank are equal to 1e-12 of
/// the largest.
#[debug_requires(eq!(transform_bar.len(), domain.transform.len()), "one adjoint per element of T")]
#[debug_requires(eq!(fock_bar.len(), domain.len() * domain.len()), "fock_bar is the whole block's")]
#[debug_requires(domain.paos.iter().all(|&mu| lt!(mu, paos.nao)), "the domain is of these PAOs")]
#[debug_requires(eq!(out.overlap.len(), paos.nao * paos.nao), "out is for paos")]
pub fn invariant_domain_adjoint(
    paos: &Paos,
    domain: &Domain,
    transform_bar: &[f64],
    fock_bar: &[f64],
    out: &mut PaosAdjoint,
) -> Result<f64> {
    let (d, m) = (domain.paos.len(), domain.len());
    if m == 0 {
        return Ok(0.0);
    }
    let (dd, dm, mm) = ((d, d), (d, m), (m, m));
    let t = &domain.transform;
    let (values, vectors) = eigh(&block(&paos.overlap, paos.nao, &domain.paos), d)?;
    let x = d - m; // the dropped eigenvectors, the smallest
    if x > 0 && values[x] - values[x - 1] <= GAP_FLOOR * values[d - 1] {
        return Err(Error::numerical(format!(
            "{}: its overlap eigenvalues {:e} and {:e} on the two sides of rank {m} are \
             degenerate, so its span has no derivative",
            name(paos, domain),
            values[x - 1],
            values[x],
        )));
    }

    // φ = Tᵀ F̃_D T: F̄̃ = T φ̄ Tᵀ, and M = T̄ + 2 F̃_D T φ̄ is all of T's.
    let fock_bar = symmetrized(fock_bar, m);
    let t_phi = matmul(t, dm, false, &fock_bar, mm, false);
    let fock_out = symmetrized(&matmul(&t_phi, dm, false, t, dm, true), d);
    let mut total = matmul(
        &block(&paos.fock, paos.nao, &domain.paos),
        dd,
        false,
        &t_phi,
        dm,
        false,
    );
    total.iter_mut().for_each(|v| *v *= 2.0);
    let of_fock = max_abs(&matmul(t, dm, true, &total, dm, false));
    let of_transform = max_abs(&matmul(t, dm, true, transform_bar, dm, false));
    add(&mut total, 1.0, transform_bar);

    // Inside the span: dT = −½ T (Tᵀ dS̃ T), the symmetric choice among the
    // orthonormal bases the energy does not tell apart.
    let inside = matmul(t, dm, true, &total, dm, false);
    let mut asymmetry = 0.0_f64;
    for q in 0..m {
        for p in 0..q {
            asymmetry = asymmetry.max(0.5 * (inside[p + q * m] - inside[q + p * m]).abs());
        }
    }
    let t_inside = matmul(t, dm, false, &symmetrized(&inside, m), mm, false);
    let mut overlap_out = matmul(&t_inside, dm, false, t, dm, true);
    overlap_out.iter_mut().for_each(|v| *v *= -0.5);

    // Out of it: with T = V R, V the kept eigenvectors, dT gains
    // V_x [V_xᵀ dS̃ V / (s_a − s_x)] R along the dropped V_x.
    if x > 0 {
        let (dropped, kept) = vectors.split_at(x * d);
        let (dx, xm) = ((d, x), (x, m));
        let r = matmul(kept, dm, true, t, dm, false);
        let leak = matmul(dropped, dx, true, &total, dm, false);
        let mut leak = matmul(&leak, xm, false, &r, mm, true);
        for a in 0..m {
            for y in 0..x {
                leak[y + a * x] /= values[x + a] - values[y];
            }
        }
        let left = matmul(dropped, dx, false, &leak, xm, false);
        add(
            &mut overlap_out,
            1.0,
            &matmul(&left, dm, false, kept, dm, true),
        );
    }
    let overlap_out = symmetrized(&overlap_out, d);

    for (q, &nu) in domain.paos.iter().enumerate() {
        for (p, &mu) in domain.paos.iter().enumerate() {
            out.overlap[mu + nu * paos.nao] += overlap_out[p + q * d];
            out.fock[mu + nu * paos.nao] += fock_out[p + q * d];
        }
    }
    let scale = of_fock.max(of_transform);
    Ok(if scale > 0.0 { asymmetry / scale } else { 0.0 })
}

/// The domain in an error: its atoms and its size.
fn name(paos: &Paos, domain: &Domain) -> String {
    let mut atoms: Vec<usize> = domain.paos.iter().map(|&mu| paos.atoms[mu]).collect();
    atoms.sort_unstable();
    atoms.dedup();
    format!(
        "the domain of atoms {atoms:?} ({} of {} PAOs)",
        domain.len(),
        domain.paos.len()
    )
}

/// The `list × list` block of the `n × n` matrix `full`.
fn block(full: &[f64], n: usize, list: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(list.len() * list.len());
    for &nu in list {
        out.extend(list.iter().map(|&mu| full[mu + nu * n]));
    }
    out
}

/// `(A + Aᵀ) / 2` of the `n × n` `a`.
fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

/// `y += factor x`.
fn add(y: &mut [f64], factor: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += factor * x);
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}
