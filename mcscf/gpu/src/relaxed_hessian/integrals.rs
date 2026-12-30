//! Maps a rotation κ to H′ and a pair of RDMs back to κ's gradient on the host, from F^I, ppaa
//! and papa.
/// F^I, ppaa and papa on the host, column-major as on the device, at
/// `(n_mo, n_core, n_act)` orbitals, and the two maps of the module's steps
/// 1 and 4; [`crate::root_rotation`] takes the adjoint too.
pub(crate) struct Integrals<'h> {
    pub(crate) orbitals: (usize, usize, usize),
    pub(crate) fi: &'h [f64],
    pub(crate) ppaa: &'h [f64],
    pub(crate) papa: &'h [f64],
}

impl Integrals<'_> {
    /// `(pq|uv)` over p, every orbital, at q over every orbital and u and v
    /// active: ppaa's contiguous column.
    fn pq_uv(&self, q: usize, u: usize, v: usize) -> &[f64] {
        let (m, _, a) = self.orbitals;
        &self.ppaa[m * (q + m * (u + a * v))..][..m]
    }

    /// `(pu|qv)` over p, every orbital, at q over every orbital and u and v
    /// active: papa's contiguous column.
    fn pu_qv(&self, q: usize, u: usize, v: usize) -> &[f64] {
        let (m, _, a) = self.orbitals;
        &self.papa[m * (q + m * (u + a * v))..][..m]
    }

    /// H′ along `kappa` (`n_mo²`, column-major): h_eff′ into `h1`, row-major
    /// `n_act²`, and (tu|vw)′ into `eri1`, row-major `n_act⁴`, X in
    /// `xs` (the module's step 1). Each integral's column is read once, p
    /// innermost.
    pub(super) fn derivative(
        &self,
        kappa: &[f64],
        h1: &mut [f64],
        eri1: &mut [f64],
        xs: &mut [f64],
    ) {
        let (m, nc, n) = self.orbitals;
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
        let column = |q: usize| &kappa[m * q..][..m];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        for v in 0..n {
            for w in 0..n {
                for u in 0..n {
                    let integrals = self.pq_uv(nc + u, v, w);
                    for t in 0..n {
                        xs[at(t, u, v, w)] = dot(column(nc + t), integrals);
                    }
                }
            }
        }
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        eri1[at(t, u, v, w)] = xs[at(t, u, v, w)]
                            + xs[at(u, t, v, w)]
                            + xs[at(v, w, t, u)]
                            + xs[at(w, v, t, u)];
                    }
                }
                let (kt, ku) = (column(nc + t), column(nc + u));
                let mut sum = dot(kt, &self.fi[m * (nc + u)..][..m]);
                for (p, k) in ku.iter().enumerate() {
                    sum += k * self.fi[nc + t + m * p];
                }
                for i in 0..nc {
                    let (j, k, l) = (
                        self.pq_uv(i, t, u),
                        self.pu_qv(i, t, u),
                        self.pu_qv(i, u, t),
                    );
                    sum += column(i)
                        .iter()
                        .zip(j.iter().zip(k.iter().zip(l)))
                        .map(|(c, (j, (k, l)))| c * (4.0 * j - k - l))
                        .sum::<f64>();
                }
                h1[t * n + u] = sum;
            }
        }
    }

    /// The gradient in κ of `h_eff′·gamma + ½ (tu|vw)′·gamma2`, κ's
    /// elements taken apart, into `into` (`n_mo²`, column-major), the
    /// symmetrized Γ in `sym` (the module's step 4): the adjoint of
    /// [`Integrals::derivative`]. Each integral's column is read once, p
    /// innermost.
    pub(crate) fn adjoint(&self, gamma: &[f64], gamma2: &[f64], sym: &mut [f64], into: &mut [f64]) {
        let (m, nc, n) = self.orbitals;
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        sym[at(t, u, v, w)] = 0.5
                            * (gamma2[at(t, u, v, w)]
                                + gamma2[at(u, t, v, w)]
                                + gamma2[at(v, w, t, u)]
                                + gamma2[at(v, w, u, t)]);
                    }
                }
            }
        }
        into.fill(0.0);
        for t in 0..n {
            let to = &mut into[m * (nc + t)..][..m];
            for u in 0..n {
                let (g, h) = (gamma[t * n + u], gamma[u * n + t]);
                for (p, (to, f)) in to.iter_mut().zip(&self.fi[m * (nc + u)..][..m]).enumerate() {
                    *to += g * f + h * self.fi[nc + u + m * p];
                }
            }
        }
        for v in 0..n {
            for w in 0..n {
                for u in 0..n {
                    let integrals = self.pq_uv(nc + u, v, w);
                    for t in 0..n {
                        let s = sym[at(t, u, v, w)];
                        for (to, j) in into[m * (nc + t)..][..m].iter_mut().zip(integrals) {
                            *to += s * j;
                        }
                    }
                }
            }
        }
        for t in 0..n {
            for u in 0..n {
                let g = gamma[t * n + u];
                for i in 0..nc {
                    let (j, k, l) = (
                        self.pq_uv(i, t, u),
                        self.pu_qv(i, t, u),
                        self.pu_qv(i, u, t),
                    );
                    for (to, (j, (k, l))) in into[m * i..][..m]
                        .iter_mut()
                        .zip(j.iter().zip(k.iter().zip(l)))
                    {
                        *to += g * (4.0 * j - k - l);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    reason = "a test's host arrays, a few thousand doubles at its shapes"
)]
mod tests {
    use fb_core::testing::Seeded;

    use super::Integrals;

    /// The maps' first loops, p outermost and the integrals read m and m²
    /// doubles apart, each product term through `f`: the identity for
    /// the map, `f64::abs` for the sum of its absolute terms.
    struct Loops<'i, 'h> {
        ints: &'i Integrals<'h>,
        f: fn(f64) -> f64,
    }

    impl Loops<'_, '_> {
        fn pq_uv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
            let (m, _, a) = self.ints.orbitals;
            self.ints.ppaa[p + m * (q + m * (u + a * v))]
        }

        fn pu_qv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
            let (m, _, a) = self.ints.orbitals;
            self.ints.papa[p + m * (q + m * (u + a * v))]
        }

        fn derivative(&self, kappa: &[f64], h1: &mut [f64], eri1: &mut [f64], xs: &mut [f64]) {
            let (m, nc, n) = self.ints.orbitals;
            let (f, fi) = (self.f, self.ints.fi);
            let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            xs[at(t, u, v, w)] = (0..m)
                                .map(|p| f(kappa[p + m * (nc + t)] * self.pq_uv(p, nc + u, v, w)))
                                .sum();
                        }
                    }
                }
            }
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            eri1[at(t, u, v, w)] = xs[at(t, u, v, w)]
                                + xs[at(u, t, v, w)]
                                + xs[at(v, w, t, u)]
                                + xs[at(w, v, t, u)];
                        }
                    }
                    let mut sum = 0.0;
                    for p in 0..m {
                        sum += f(kappa[p + m * (nc + t)] * fi[p + m * (nc + u)])
                            + f(kappa[p + m * (nc + u)] * fi[nc + t + m * p]);
                        for i in 0..nc {
                            let k = kappa[p + m * i];
                            sum += f(4.0 * k * self.pq_uv(p, i, t, u))
                                + f(-k * self.pu_qv(p, i, t, u))
                                + f(-k * self.pu_qv(p, i, u, t));
                        }
                    }
                    h1[t * n + u] = sum;
                }
            }
        }

        fn adjoint(&self, gamma: &[f64], gamma2: &[f64], sym: &mut [f64], into: &mut [f64]) {
            let (m, nc, n) = self.ints.orbitals;
            let (f, fi) = (self.f, self.ints.fi);
            let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            sym[at(t, u, v, w)] = 0.5
                                * (f(gamma2[at(t, u, v, w)])
                                    + f(gamma2[at(u, t, v, w)])
                                    + f(gamma2[at(v, w, t, u)])
                                    + f(gamma2[at(v, w, u, t)]));
                        }
                    }
                }
            }
            into.fill(0.0);
            for p in 0..m {
                for t in 0..n {
                    let mut sum = 0.0;
                    for u in 0..n {
                        sum += f(gamma[t * n + u] * fi[p + m * (nc + u)])
                            + f(gamma[u * n + t] * fi[nc + u + m * p]);
                        for v in 0..n {
                            for w in 0..n {
                                sum += f(sym[at(t, u, v, w)] * self.pq_uv(p, nc + u, v, w));
                            }
                        }
                    }
                    into[p + m * (nc + t)] += sum;
                }
                for i in 0..nc {
                    let mut sum = 0.0;
                    for t in 0..n {
                        for u in 0..n {
                            let g = gamma[t * n + u];
                            sum += f(4.0 * g * self.pq_uv(p, i, t, u))
                                + f(-g * self.pu_qv(p, i, t, u))
                                + f(-g * self.pu_qv(p, i, u, t));
                        }
                    }
                    into[p + m * i] += sum;
                }
            }
        }
    }

    /// The bar for an element of `n` terms whose absolute values sum to
    /// `s`, two summation orders apart: each within γ_(n+2) s of the exact
    /// sum (a term two roundings, its product and its coefficient's),
    /// γ_k ≈ k u, u = ε / 2.
    fn bar(n: usize, s: f64) -> f64 {
        (n + 2) as f64 * f64::EPSILON * s
    }

    /// Every `got` within [`bar`] of `want`, `abs` the sums of absolute
    /// terms, `n` the terms an element sums.
    fn within(name: &str, got: &[f64], want: &[f64], abs: &[f64], n: usize) {
        for (i, ((g, w), s)) in got.iter().zip(want).zip(abs).enumerate() {
            assert!(
                (g - w).abs() <= bar(n, *s),
                "{name}[{i}]: {g:e} against {w:e}, bar {:e}",
                bar(n, *s)
            );
        }
    }

    /// The shapes the maps are checked at, `(n_mo, n_core, n_act)`: a core
    /// and none, each with active orbitals among p.
    const SHAPES: [(usize, usize, usize); 2] = [(11, 3, 4), (7, 0, 3)];

    /// Each map in memory order against its first loops at seeded random
    /// inputs, within the rounding of two summation orders; and the
    /// adjoint identity ⟨Jᵀ(γ, Γ), κ⟩ = ⟨h_eff′, γ⟩ + ½ ⟨(tu|vw)′, Γ⟩
    /// between the new maps, to the same bound over the dot's terms too.
    #[test]
    fn maps_in_memory_order_match_the_first_loops_and_are_adjoint() {
        for (seed, &(m, nc, n)) in (1_u64..).zip(&SHAPES) {
            let (n2, n4) = (n * n, n * n * n * n);
            let fi = Seeded::splitmix64(seed).uniform(m * m);
            let ppaa = Seeded::splitmix64(seed << 8 | 1).uniform(m * m * n2);
            let papa = Seeded::splitmix64(seed << 8 | 2).uniform(m * m * n2);
            let ints = Integrals {
                orbitals: (m, nc, n),
                fi: &fi,
                ppaa: &ppaa,
                papa: &papa,
            };
            let first = Loops {
                ints: &ints,
                f: |x| x,
            };
            let magnitudes = Loops {
                ints: &ints,
                f: f64::abs,
            };
            let kappa = Seeded::splitmix64(seed << 8 | 3).uniform(m * m);
            let gamma = Seeded::splitmix64(seed << 8 | 4).uniform(n2);
            let gamma2 = Seeded::splitmix64(seed << 8 | 5).uniform(n4);

            let (mut h1, mut eri1, mut xs) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            ints.derivative(&kappa, &mut h1, &mut eri1, &mut xs);
            let (mut h1_w, mut eri1_w, mut xs_w) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            first.derivative(&kappa, &mut h1_w, &mut eri1_w, &mut xs_w);
            let (mut h1_s, mut eri1_s, mut xs_s) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            magnitudes.derivative(&kappa, &mut h1_s, &mut eri1_s, &mut xs_s);
            within("X", &xs, &xs_w, &xs_s, m);
            within("(tu|vw)′", &eri1, &eri1_w, &eri1_s, 4 * m);
            within("h_eff′", &h1, &h1_w, &h1_s, m * (2 + 3 * nc));

            let (mut sym, mut into) = (vec![0.0; n4], vec![0.0; m * m]);
            ints.adjoint(&gamma, &gamma2, &mut sym, &mut into);
            let (mut sym_w, mut into_w) = (vec![0.0; n4], vec![0.0; m * m]);
            first.adjoint(&gamma, &gamma2, &mut sym_w, &mut into_w);
            let (mut sym_s, mut into_s) = (vec![0.0; n4], vec![0.0; m * m]);
            magnitudes.adjoint(&gamma, &gamma2, &mut sym_s, &mut into_s);
            let terms = (2 * n + n * n2).max(3 * n2);
            within("Γ symmetrized", &sym, &sym_w, &sym_s, 4);
            within("the adjoint", &into, &into_w, &into_s, terms);

            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
            let dot_abs =
                |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b.abs()).sum::<f64>();
            let lhs = dot(&into, &kappa);
            let rhs = dot(&h1, &gamma) + 0.5 * dot(&eri1, &gamma2);
            let s =
                dot_abs(&into_s, &kappa) + dot_abs(&h1_s, &gamma) + 0.5 * dot_abs(&eri1_s, &gamma2);
            let n_dot = terms.max(4 * m).max(m * (2 + 3 * nc)) + m * m;
            assert!(
                (lhs - rhs).abs() <= bar(n_dot, s),
                "⟨Jᵀw, κ⟩ {lhs:e} against ⟨w, Jκ⟩ {rhs:e}, bar {:e}",
                bar(n_dot, s)
            );
        }
    }
}
