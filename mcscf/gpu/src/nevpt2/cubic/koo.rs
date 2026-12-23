//! Eq. koo3 (`docs/nevpt2_cubic.md`, "The κ_oo rows at third order"): what
//! κ_oo adds to Ψ's third path derivative and the multiplier term past
//! their parts along (κ_nr, c), over n coordinates, on the host.
//!
//! # The ordered term
//!
//! For antisymmetric a, ⟨X, [a, Y]⟩ = −⟨[a, X], Y⟩, so eq. koo3's three
//! sums are one over the six orderings of
//!
//! ```text
//! o(A, B, C) = −⟨P^A, [κ_nr^B, κ_oo^C]⟩
//! P^A        = −1/12 [κ_nr^A, G] − ⅙ [κ_oo^A, G] + ½ W^A,    W^A = Ψ̇^A + Γ̂^A
//! ```
//!
//! with G = −½ (X_N − X_Nᵀ), the Lagrangian's stationarity. P^A is four
//! `n_mo³` products a coordinate and each (A, B) pair's commutator two
//! more, dotted with every κ_oo^C: `k² n_mo³` in all, the zeros of κ's
//! blocks skipped.

use contracts::debug_requires;
use fb_core::eq;

/// Eq. koo3's rows over the k coordinates (the module's ordered term),
/// `k³` at `(A k + B) k + C`, symmetric by its sum over the orderings. At
/// the source term X_N (`n_mo²`, of N's adjoint at the point); `kappa`
/// the coordinates' (κ_nr, κ_oo), antisymmetric on their own blocks; and
/// `w` each coordinate's W^A = Ψ̇^A + Γ̂^A, ∇_K's antisymmetric matrix
/// (half the packed covector on each entry) on the nonredundant block:
/// Ψ̇^A the tangent of ∇_K Ψ along the coordinate's path (b^A's E_cas and
/// Z shares), Γ̂^A the CASSCF operator's orbital rows at
/// λ̂^A = (Z^A + [κ_oo^A, Z], z^A). Every matrix `n_mo²` column-major, a
/// coordinate each.
///
/// ```
/// use fb_mcscf::nevpt2::cubic::koo::koo_rows;
///
/// // With no κ_oo there are no rows.
/// let (m, k) = (3, 2);
/// let x_n: Vec<f64> = (0..m * m).map(|e| e as f64).collect();
/// let nr = [0.0, 0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0].repeat(k);
/// let rows = koo_rows(m, &x_n, (&nr, &vec![0.0; k * m * m]), &nr);
/// assert_eq!(rows, vec![0.0; k * k * k]);
/// ```
#[debug_requires(eq!(x_n.len(), n_mo * n_mo), "X_N is n_mo²")]
#[debug_requires(
    eq!(w.len() % (n_mo * n_mo), 0)
        && eq!(kappa.0.len(), w.len())
        && eq!(kappa.1.len(), w.len()),
    "the stacks are whole coordinates"
)]
#[must_use]
pub fn koo_rows(n_mo: usize, x_n: &[f64], kappa: (&[f64], &[f64]), w: &[f64]) -> Vec<f64> {
    let (m, m2) = (n_mo, n_mo * n_mo);
    let k = w.len().checked_div(m2).unwrap_or(0);
    let (nr, oo) = kappa;
    #[allow(clippy::disallowed_methods, reason = "G and the work on the host")]
    let g: Vec<f64> = (0..m2)
        .map(|e| -0.5 * (x_n[e] - x_n[e / m + m * (e % m)]))
        .collect();
    #[allow(clippy::disallowed_macros, reason = "two n_mo² works on the host")]
    let (mut p, mut q) = (vec![0.0; m2], vec![0.0; m2]);
    #[allow(clippy::disallowed_macros, reason = "the k³ ordered terms on the host")]
    let mut o = vec![0.0; k * k * k];
    for a in 0..k {
        for (pe, we) in p.iter_mut().zip(&w[a * m2..(a + 1) * m2]) {
            *pe = 0.5 * we;
        }
        commutator(m, -1.0 / 12.0, &nr[a * m2..(a + 1) * m2], &g, &mut p);
        commutator(m, -1.0 / 6.0, &oo[a * m2..(a + 1) * m2], &g, &mut p);
        for b in 0..k {
            q.fill(0.0);
            commutator(m, 1.0, &nr[b * m2..(b + 1) * m2], &p, &mut q);
            // −⟨P^A, [κ_nr^B, κ_oo^C]⟩ = ⟨[κ_nr^B, P^A], κ_oo^C⟩.
            for c in 0..k {
                o[(a * k + b) * k + c] = q
                    .iter()
                    .zip(&oo[c * m2..(c + 1) * m2])
                    .map(|(x, y)| x * y)
                    .sum();
            }
        }
    }
    let at3 = |(a, b, c): (usize, usize, usize)| (a * k + b) * k + c;
    #[allow(clippy::disallowed_methods, reason = "the k³ result on the host")]
    let out = (0..k * k * k)
        .map(|e| {
            let (a, b, c) = (e / (k * k), (e / k) % k, e % k);
            [
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            ]
            .map(|s| o[at3(s)])
            .iter()
            .sum()
        })
        .collect();
    out
}

/// `out += s (x y − y x)`, `n × n` column-major, each product skipping
/// its right factor's zeros.
fn commutator(n: usize, s: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    for (left, right, sign) in [(x, y, s), (y, x, -s)] {
        for j in 0..n {
            for l in 0..n {
                let r = right[l + n * j];
                if r == 0.0 {
                    continue;
                }
                let (col, r) = (&left[n * l..n * (l + 1)], sign * r);
                for (o, v) in out[n * j..n * (j + 1)].iter_mut().zip(col) {
                    *o += v * r;
                }
            }
        }
    }
}
