//! The DF-CCSD Hessian's response part from its stacks
//! (`docs/ccsd_hessian.md`, "The Hessian", the response part): each
//! perturbation's products of `n_mo²` matrices and every element's terms,
//! traces of two of them ([`part`]), on the host. The `fb-steps` step
//! `ccsd_hessian_response` forms the stacks and calls it.

use contracts::debug_requires;
use fb_core::{eq, le};

/// The terms' names, as [`part`] orders them: with x and y nuclear
/// coordinates, the factor 2 of the page's trace form in each,
///
/// ```text
/// fixed_fock      2 (U^x·F^[y] + U^y·F^[x])
/// core_rotation   2 U^x·(h U^y D_rel)
/// overlap_w      −2 (S^[y]·(U^x W) + S^[x]·(U^y W))
/// rotation_w     −2 U^y·(U^x W)
/// rotated_stack   2 U^y·K^x
/// store_fock      2 (U^y·Y^(x) + U^x·Y^(y))
/// ```
///
/// each symmetric in x and y.
pub const TERMS: [&str; 6] = [
    "fixed_fock",
    "core_rotation",
    "overlap_w",
    "rotation_w",
    "rotated_stack",
    "store_fock",
];

/// The response part's terms into `terms`, [`TERMS`]' each `X × X` at `x X
/// + y` in turn, over the `X` perturbations of the stacks, every matrix `n
/// × n` row-major in the SCF's orbitals:
///
/// - the constants `[h, D_rel, W]`, the core Hamiltonian, the relaxed
///   density and the energy-weighted density;
/// - the stacks `[U, F^[x], S^[x], Y, K]`, `n² × X` each, a matrix a
///   perturbation: U^x over every orbital pair, the generalized Fock
///   matrix's fixed-orbital derivative `F^[x] = h^[x] D_rel + Σ_Q (L⁻¹
///   T^[x])_Q Γ3_rel,Q`, the overlap derivative, and the amplitudes'
///   step's Y^(x) and K^x;
/// - the products it forms, `[h U^x D_rel, U^x W]`, `n² × X` each,
///   through `half`, `n²`.
#[debug_requires(eq!(constants.map(<[f64]>::len), [n * n; 3]), "the constants are n × n")]
#[debug_requires(le!(1, n), "an orbital")]
#[debug_requires(
    stacks.iter().all(|s| s.len() == stacks[0].len()) && eq!(stacks[0].len() % (n * n), 0),
    "the stacks are n² × X each"
)]
#[debug_requires(
    products.iter().all(|p| p.len() == stacks[0].len()),
    "the products are the stacks' shape"
)]
#[debug_requires(eq!(half.len(), n * n), "half is n × n")]
#[debug_requires(
    eq!(terms.len(), TERMS.len() * (stacks[0].len() / (n * n)).pow(2)),
    "a term is X × X"
)]
pub fn part(
    n: usize,
    constants: [&[f64]; 3],
    stacks: [&[f64]; 5],
    products: [&mut [f64]; 2],
    half: &mut [f64],
    terms: &mut [f64],
) {
    let [h, d_rel, w] = constants;
    let [u, f, s, y, k] = stacks;
    let [hud, uw] = products;
    let n2 = n * n;
    let count = u.len() / n2;
    let at = |x: usize| x * n2..(x + 1) * n2;
    for x in 0..count {
        let m = at(x);
        half.fill(0.0);
        product(n, h, &u[m.clone()], half);
        hud[m.clone()].fill(0.0);
        product(n, half, d_rel, &mut hud[m.clone()]);
        uw[m.clone()].fill(0.0);
        product(n, &u[m.clone()], w, &mut uw[m]);
    }
    let block = count * count;
    for x in 0..count {
        let mx = at(x);
        for y_at in 0..count {
            let my = at(y_at);
            let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
            let (ux, uy) = (&u[mx.clone()], &u[my.clone()]);
            let values = [
                2.0 * (dot(ux, &f[my.clone()]) + dot(uy, &f[mx.clone()])),
                2.0 * dot(ux, &hud[my.clone()]),
                -2.0 * (dot(&s[my.clone()], &uw[mx.clone()])
                    + dot(&s[mx.clone()], &uw[my.clone()])),
                -2.0 * dot(uy, &uw[mx.clone()]),
                2.0 * dot(uy, &k[mx.clone()]),
                2.0 * (dot(uy, &y[mx.clone()]) + dot(ux, &y[my.clone()])),
            ];
            for (term, value) in values.into_iter().enumerate() {
                terms[term * block + x * count + y_at] = value;
            }
        }
    }
}

/// `out += a b`, `n × n` row-major.
fn product(n: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    for (a_row, out_row) in a.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        for (a_pr, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (o, b_rq) in out_row.iter_mut().zip(b_row) {
                *o += a_pr * b_rq;
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_macros,
    reason = "a unit test's own small arrays, outside any step's body"
)]
mod tests {
    use super::{TERMS, part};

    /// A seeded `n × n` matrix, symmetric where `symmetric`.
    fn matrix(n: usize, seed: u64, symmetric: bool) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut m: Vec<f64> = (0..n * n).map(|_| next()).collect();
        if symmetric {
            for p in 0..n {
                for q in 0..p {
                    m[q * n + p] = m[p * n + q];
                }
            }
        }
        m
    }

    /// `a b`, `n × n` row-major, by the definition.
    fn times(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                out[p * n + q] = (0..n).map(|r| a[p * n + r] * b[r * n + q]).sum();
            }
        }
        out
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    /// The terms at seeded stacks are the page's trace form, by name,
    /// element for element, and each is symmetric at symmetric h, D_rel,
    /// W and `S^[x]` and a K^x of the stack's shape `K^x = B U^x Γ` with
    /// B and Γ symmetric.
    #[test]
    fn the_terms_are_the_trace_forms_and_each_is_symmetric() {
        let (n, count) = (5, 3);
        let n2 = n * n;
        let [h, d, w] = [1, 2, 3].map(|s| matrix(n, s, true));
        let (b, g) = (matrix(n, 4, true), matrix(n, 5, true));
        let col = |seed: u64, symmetric: bool| -> Vec<f64> {
            (0..count)
                .flat_map(|x| matrix(n, seed + 10 * x as u64, symmetric))
                .collect()
        };
        let (u, f, s, y) = (col(6, false), col(8, false), col(9, true), col(11, false));
        let k: Vec<f64> = (0..count)
            .flat_map(|x| times(n, &times(n, &b, &u[x * n2..][..n2]), &g))
            .collect();
        let mut products = [(); 2].map(|()| vec![0.0; n2 * count]);
        let mut half = vec![0.0; n2];
        let mut terms = vec![0.0; TERMS.len() * count * count];
        {
            let [hud, uw] = &mut products;
            part(
                n,
                [&h, &d, &w],
                [&u, &f, &s, &y, &k],
                [hud, uw],
                &mut half,
                &mut terms,
            );
        }
        let m = |stack: &[f64], x: usize| stack[x * n2..][..n2].to_vec();
        let mut most = 0.0_f64;
        let block = count * count;
        for x in 0..count {
            for yy in 0..count {
                let (ux, uy) = (m(&u, x), m(&u, yy));
                let want = [
                    2.0 * (dot(&ux, &m(&f, yy)) + dot(&uy, &m(&f, x))),
                    2.0 * dot(&ux, &times(n, &times(n, &h, &uy), &d)),
                    -2.0 * (dot(&ux, &times(n, &m(&s, yy), &w))
                        + dot(&uy, &times(n, &m(&s, x), &w))),
                    -2.0 * dot(&ux, &times(n, &uy, &w)),
                    2.0 * dot(&uy, &m(&k, x)),
                    2.0 * (dot(&uy, &m(&y, x)) + dot(&ux, &m(&y, yy))),
                ];
                for (t, want) in want.into_iter().enumerate() {
                    let got = terms[t * block + x * count + yy];
                    let mirror = terms[t * block + yy * count + x];
                    assert!(
                        (got - want).abs() <= 1e-13 && (got - mirror).abs() <= 1e-13,
                        "{}: ({x}, {yy}) {got} against {want}, its mirror {mirror}",
                        TERMS[t]
                    );
                    most = most.max(want.abs());
                }
            }
        }
        assert!(most > 0.1, "the terms are not all small: {most}");
    }
}
