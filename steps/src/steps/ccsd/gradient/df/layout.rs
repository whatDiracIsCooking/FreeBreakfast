//! CCSD's `df_gradient`'s two slabs in the store's layout
//! (`docs/ccsd_gradient.md`, "The store"): `(Q, p, q)` at `Q + n_aux (p +
//! n q)`, the aux index fastest, as `EriManager::gradient_stores` reads
//! them.

use fb_core::primitives::{lower_index, triangle_len};

/// S⁰ into `store` from Γ3_rel in aux rows (`Γ3_Q,pq` at `q + n (p + n
/// Q)`), into the store's layout, `(Q, p, q)` at `Q + n_aux (p + n q)`,
/// times −½.
pub(super) fn store_of(g3: &[f64], (q, n): (usize, usize), store: &mut [f64]) {
    for (pq, column) in store.chunks_exact_mut(q).enumerate() {
        let (p, r) = (pq % n, pq / n);
        for (aux, s) in column.iter_mut().enumerate() {
            *s = -0.5 * g3[r + n * (p + n * aux)];
        }
    }
}

/// B in the store's layout, `(Q, p, r)` at `Q + n_aux (p + n r)`, from
/// the MO store's three blocks (`EriManager::mo_store`'s rows, the
/// triangles packed by rows of their lower triangles) at `n_occ` occupied
/// and `n_vir` virtual orbitals.
pub(super) fn partner_of(
    [oo, vo, vv]: [&[f64]; 3],
    (q, n_occ, n_vir): (usize, usize, usize),
    partner: &mut [f64],
) {
    let n = n_occ + n_vir;
    let (n_oo, n_vo, n_vv) = (triangle_len(n_occ), n_vir * n_occ, triangle_len(n_vir));
    let mut put = |aux: usize, p: usize, r: usize, x: f64| {
        partner[aux + q * (p + n * r)] = x;
        partner[aux + q * (r + n * p)] = x;
    };
    for aux in 0..q {
        let row = &oo[n_oo * aux..n_oo * (aux + 1)];
        for i in 0..n_occ {
            for j in 0..=i {
                put(aux, i, j, row[lower_index(i, j)]);
            }
        }
        let row = &vo[n_vo * aux..n_vo * (aux + 1)];
        for i in 0..n_occ {
            for a in 0..n_vir {
                put(aux, n_occ + a, i, row[a + n_vir * i]);
            }
        }
        let row = &vv[n_vv * aux..n_vv * (aux + 1)];
        for a in 0..n_vir {
            for b in 0..=a {
                put(aux, n_occ + a, n_occ + b, row[lower_index(a, b)]);
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    reason = "a unit test's own small arrays, outside any step's body"
)]
mod tests {
    use super::*;

    /// The store's layout from Γ3's aux rows and the MO store's packed
    /// blocks, each element where `EriManager::gradient_stores` reads it.
    #[test]
    fn the_store_and_its_partner_are_laid_out_as_the_pass_reads_them() {
        let (q, no, v) = (3, 2, 3);
        let n = no + v;
        let value = |k: usize| ((k * 7919) % 101) as f64 / 101.0 - 0.5;
        // A symmetric B, row-major per Q, and its packed blocks.
        let mut b = vec![0.0; q * n * n];
        for aux in 0..q {
            for p in 0..n {
                for r in 0..=p {
                    let x = value(aux * 1000 + p * 31 + r);
                    b[aux * n * n + p * n + r] = x;
                    b[aux * n * n + r * n + p] = x;
                }
            }
        }
        let (n_oo, n_vv) = (triangle_len(no), triangle_len(v));
        let (mut oo, mut vo, mut vv) = (
            vec![0.0; q * n_oo],
            vec![0.0; q * v * no],
            vec![0.0; q * n_vv],
        );
        for aux in 0..q {
            let at = |p: usize, r: usize| b[aux * n * n + p * n + r];
            for i in 0..no {
                for j in 0..=i {
                    oo[aux * n_oo + lower_index(i, j)] = at(i, j);
                }
                for a in 0..v {
                    vo[aux * v * no + a + v * i] = at(no + a, i);
                }
            }
            for a in 0..v {
                for c in 0..=a {
                    vv[aux * n_vv + lower_index(a, c)] = at(no + a, no + c);
                }
            }
        }
        let mut partner = vec![f64::NAN; q * n * n];
        partner_of([&oo, &vo, &vv], (q, no, v), &mut partner);
        let mut store = vec![f64::NAN; q * n * n];
        store_of(&b, (q, n), &mut store);
        for aux in 0..q {
            for p in 0..n {
                for r in 0..n {
                    let want = b[aux * n * n + p * n + r];
                    let at = aux + q * (p + n * r);
                    assert_eq!(partner[at].to_bits(), want.to_bits(), "B {aux} {p} {r}");
                    assert_eq!(store[at].to_bits(), (-0.5 * want).to_bits(), "S⁰");
                }
            }
        }
    }
}
