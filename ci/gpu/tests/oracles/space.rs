//! The host references over a restricted space (`docs/rasscf.md`, "The
//! space"): σ, diag(H), the 1-RDM, the transition 1- and 2-RDMs and S²
//! of vectors of a [`Space`] by plain loops over the determinants of its
//! two sets, each read and written
//! through [`Space::element`], a determinant the space does not hold read
//! as zero and never written. Where the device gathers over the extended
//! space's rows found from its block tables, these scatter over every pair
//! of the sets' strings, so an agreement is two algorithms agreeing on
//! P H P c, or on the RDMs between two vectors of the space.
//!
//! The integrals are the parent module's; a vector is over the space's
//! elements. [`embed`] puts one in the whole CAS sector, where the parent
//! module's oracles take it, the space's RDMs being those of the embedded
//! vectors; [`host_trans_dm2_within_the_space`] is dm2 with its
//! intermediate cut to the space itself, the planted miss. [`RAS_SPACES`]
//! and [`LOWER_SPACES`] are the device cases' spaces, [`Ras`] one of them
//! built.

use fb_ci::strings::{Space, StringSet};

/// A RAS space's spec: n, (N_α, N_β), `ras = [n1, n2, n3]` and
/// (`min_holes`, `max_holes`, `max_electrons`).
pub(crate) type RasSpec = (usize, (usize, usize), [usize; 3], (usize, usize, usize));

/// The four RAS spaces of the RASPT2 goldens, typed in from their specs.
/// The first three bind; the last, at limits RAS1's one orbital and RAS3's
/// one cannot reach, does not.
pub(crate) const RAS_SPACES: [RasSpec; 4] = [
    (4, (2, 2), [1, 2, 1], (0, 1, 1)),
    (4, (2, 1), [1, 1, 2], (0, 1, 1)),
    (6, (3, 3), [2, 2, 2], (0, 2, 2)),
    (4, (2, 2), [1, 2, 1], (0, 2, 2)),
];

/// Four RAS spaces with a lower limit on RAS1's holes, those
/// `experimental/ras/hexs/results/rdm/reach.json` measured the extended
/// space's reach on: one hole and two in RAS1's one orbital, one to two in
/// two orbitals, and three there, whose extended space's lower limit is
/// above 0.
pub(crate) const LOWER_SPACES: [RasSpec; 4] = [
    (5, (3, 3), [1, 4, 0], (1, 1, 0)),
    (5, (3, 3), [1, 4, 0], (2, 2, 0)),
    (6, (3, 3), [2, 3, 1], (1, 2, 1)),
    (6, (3, 3), [2, 3, 1], (3, 3, 1)),
];

/// A RAS space: its subspaces' orbital counts, its two sets, built at one
/// more hole and electron than its limits, the space and its extended space
/// over them, and the CAS sector's sets of the same orbitals and electrons.
pub(crate) struct Ras {
    pub ras: [usize; 3],
    pub alpha: StringSet,
    pub beta: StringSet,
    pub space: Space,
    pub extended: Space,
    pub cas: (StringSet, StringSet),
}

impl Ras {
    /// The space of a spec, its extended space one hole below as one
    /// above.
    pub(crate) fn new((n, (na, nb), ras, (fewest, holes, electrons)): RasSpec) -> Self {
        let [n1, _, n3] = ras;
        let set = |e| StringSet::restricted(n, e, n1, n3, holes + 1, electrons + 1).unwrap();
        let (alpha, beta) = (set(na), set(nb));
        let space = Space::new(&alpha, &beta, fewest, holes, electrons).unwrap();
        let below = fewest.saturating_sub(1);
        let extended = Space::new(&alpha, &beta, below, holes + 1, electrons + 1).unwrap();
        let cas = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        Self {
            ras,
            alpha,
            beta,
            space,
            extended,
            cas,
        }
    }

    /// The sets and the spaces, as a device case's runner takes them.
    pub(crate) fn device(&self) -> ((&StringSet, &StringSet), Option<(&Space, &Space)>) {
        (
            (&self.alpha, &self.beta),
            Some((&self.space, &self.extended)),
        )
    }

    /// The sets and the space, as the oracles take them.
    pub(crate) fn oracle(&self) -> (&StringSet, &StringSet, &Space) {
        (&self.alpha, &self.beta, &self.space)
    }

    /// `c`, a vector of the space, in the CAS sector's full layout.
    pub(crate) fn embed(&self, c: &[f64]) -> Vec<f64> {
        embed(self.oracle(), (&self.cas.0, &self.cas.1), c)
    }

    /// `f`, `n × n` row-major, with f_tu zeroed for t and u in different
    /// subspaces, F̂′'s active block (`docs/caspt2.md`, "The zeroth-order
    /// Hamiltonian").
    pub(crate) fn zeroed_between(&self, f: &[f64]) -> Vec<f64> {
        let n = self.alpha.n_orbitals();
        let [n1, n2, _] = self.ras;
        let subspace = |p: usize| usize::from(p >= n1) + usize::from(p >= n1 + n2);
        (0..n * n)
            .map(|k| {
                if subspace(k / n) == subspace(k % n) {
                    f[k]
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// σ = P H P c: for every pair (ka, kb) of the sets' strings, D_K =
/// (E c)_K over K's lists, its targets read through the space; σ_K +=
/// Σ k D_K for K in the space; G_K = ½ (tu|vw) D_K, and σ_I += ⟨I|E_tu|K⟩
/// G_K[tu] scattered over K's lists to the I the space holds.
pub(crate) fn host_sigma_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    e_core: f64,
    h_eff: &[f64],
    eri: &[f64],
    c: &[f64],
) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let at = |t: usize, u: usize, v: usize, w: usize| eri[((t * n + u) * n + v) * n + w];
    let mut k = vec![0.0; n * n];
    for t in 0..n {
        for w in 0..n {
            let sum: f64 = (0..n).map(|u| at(t, u, u, w)).sum();
            k[t * n + w] = h_eff[t * n + w] - 0.5 * sum;
        }
    }
    let element = |a: u32, b: u32| {
        (a != u32::MAX && b != u32::MAX)
            .then(|| space.element(a as usize, b as usize))
            .flatten()
    };
    let mut sigma: Vec<f64> = c.iter().map(|x| e_core * x).collect();
    let mut d = vec![0.0; n * n];
    let mut g = vec![0.0; n * n];
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            d.fill(0.0);
            let (a, b) = (ka as u32, kb as u32);
            for r in alpha.replacements(ka) {
                if let Some(from) = element(r.target, b) {
                    d[r.q as usize * n + r.p as usize] += f64::from(r.sign) * c[from];
                }
            }
            for r in beta.replacements(kb) {
                if let Some(from) = element(a, r.target) {
                    d[r.q as usize * n + r.p as usize] += f64::from(r.sign) * c[from];
                }
            }
            if d.iter().all(|x| *x == 0.0) {
                continue;
            }
            if let Some(det) = element(a, b) {
                sigma[det] += k.iter().zip(&d).map(|(x, y)| x * y).sum::<f64>();
            }
            g.fill(0.0);
            for (vw, &dv) in d.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                for (tu, gt) in g.iter_mut().enumerate() {
                    *gt += 0.5 * eri[tu * n * n + vw] * dv;
                }
            }
            for r in alpha.replacements(ka) {
                if let Some(to) = element(r.target, b) {
                    sigma[to] += f64::from(r.sign) * g[r.p as usize * n + r.q as usize];
                }
            }
            for r in beta.replacements(kb) {
                if let Some(to) = element(a, r.target) {
                    sigma[to] += f64::from(r.sign) * g[r.p as usize * n + r.q as usize];
                }
            }
        }
    }
    sigma
}

/// diag(H) of the space's determinants, by element: the parent module's
/// [`host_diagonal`](super::host_diagonal) over every pair of the sets'
/// strings, each the space holds put at its element.
pub(crate) fn host_diagonal_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    e_core: f64,
    h_eff: &[f64],
    eri: &[f64],
) -> Vec<f64> {
    let every = super::host_diagonal(alpha, beta, e_core, h_eff, eri);
    let mut out = vec![f64::NAN; space.dimension()];
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            if let Some(det) = space.element(ka, kb) {
                out[det] = every[ka * beta.count() + kb];
            }
        }
    }
    out
}

/// The spin-summed 1-RDM `γ_pq = ⟨c|E_pq|c⟩`, `n × n` row-major,
/// [`host_trans_rdm1_space`] of `c` with itself.
pub(crate) fn host_rdm1_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    c: &[f64],
) -> Vec<f64> {
    host_trans_rdm1_space((alpha, beta, space), c, c)
}

/// The spin-summed transition 1-RDM `γ_pq = ⟨bra|E_pq|ket⟩`, `n × n`
/// row-major: each `a†_p a_q |K⟩ = s |J⟩` of either spin, K and J both of
/// the space, adds `s bra_J ket_K` to `γ_pq`.
pub(crate) fn host_trans_rdm1_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    bra: &[f64],
    ket: &[f64],
) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let mut gamma = vec![0.0; n * n];
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            let Some(k) = space.element(ka, kb) else {
                continue;
            };
            for r in alpha.replacements(ka) {
                if r.target == u32::MAX {
                    continue;
                }
                if let Some(j) = space.element(r.target as usize, kb) {
                    gamma[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[j] * ket[k];
                }
            }
            for r in beta.replacements(kb) {
                if r.target == u32::MAX {
                    continue;
                }
                if let Some(j) = space.element(ka, r.target as usize) {
                    gamma[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[j] * ket[k];
                }
            }
        }
    }
    gamma
}

/// The unsymmetrized transition RDMs of two vectors of the space,
/// `γ_tw = ⟨bra|E_tw|ket⟩` ([`host_trans_rdm1_space`]) and
/// `Γ_tuvw = ⟨bra|E_tu E_vw|ket⟩ − δ_uv γ_tw`, `n⁴` row-major: `x_K[vw] =
/// ⟨K|E_vw|ket⟩` scattered from each J of the space over J's lists into
/// every pair K of the sets' strings, then per K `⟨bra|E_tu|K⟩` over K's
/// lists to the I the space holds and its outer product with `x_K` added
/// element by element. Where the device gathers both over the extended
/// space's rows found from its block tables, this runs the intermediate
/// sum over every pair of strings the sets hold, so an agreement also says
/// the extended space misses no K. A vector's `rdm12` is this of it with
/// itself, and the symmetrized `trans_rdm12` the mean of the two orders.
pub(crate) fn host_trans_rdm12_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    bra: &[f64],
    ket: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let nb = beta.count();
    let gamma = host_trans_rdm1_space((alpha, beta, space), bra, ket);
    // x[K nn + vw] = ⟨K|E_vw|ket⟩ over every pair K of the sets' strings.
    let mut x = vec![0.0; alpha.count() * nb * nn];
    for ja in 0..alpha.count() {
        for jb in 0..nb {
            let Some(j) = space.element(ja, jb) else {
                continue;
            };
            for r in alpha.replacements(ja) {
                if r.target != u32::MAX {
                    let k = r.target as usize * nb + jb;
                    x[k * nn + r.p as usize * n + r.q as usize] += f64::from(r.sign) * ket[j];
                }
            }
            for r in beta.replacements(jb) {
                if r.target != u32::MAX {
                    let k = ja * nb + r.target as usize;
                    x[k * nn + r.p as usize * n + r.q as usize] += f64::from(r.sign) * ket[j];
                }
            }
        }
    }
    let mut gamma2 = vec![0.0; nn * nn];
    let mut y = vec![0.0; nn];
    for ka in 0..alpha.count() {
        for kb in 0..nb {
            let xk = &x[(ka * nb + kb) * nn..][..nn];
            if xk.iter().all(|v| *v == 0.0) {
                continue;
            }
            // y[tu] = ⟨bra|E_tu|K⟩: a†_t a_u |K⟩ = s |I⟩, I of the space.
            y.fill(0.0);
            for r in alpha.replacements(ka) {
                if r.target == u32::MAX {
                    continue;
                }
                if let Some(i) = space.element(r.target as usize, kb) {
                    y[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[i];
                }
            }
            for r in beta.replacements(kb) {
                if r.target == u32::MAX {
                    continue;
                }
                if let Some(i) = space.element(ka, r.target as usize) {
                    y[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[i];
                }
            }
            for (tu, &yt) in y.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                for (vw, &xv) in xk.iter().enumerate() {
                    gamma2[tu * nn + vw] += yt * xv;
                }
            }
        }
    }
    for t in 0..n {
        for u in 0..n {
            for w in 0..n {
                gamma2[((t * n + u) * n + u) * n + w] -= gamma[t * n + w];
            }
        }
    }
    (gamma, gamma2)
}

/// S² c over the space, `S² = S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`:
/// the constant part, then per determinant K of the space, `−⟨J|E^β_qp
/// E^α_pq|K⟩ c_K` scattered over each α link of K and its β partner, found
/// by a search of K's β list, to the J the space holds. The parent
/// module's [`host_spin_square`](super::host_spin_square) over the space's
/// elements; S² keeps every orbital's occupation, so no J it reaches from
/// the space lies outside it.
pub(crate) fn host_spin_square_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    c: &[f64],
) -> Vec<f64> {
    let two_sz = alpha.n_electrons() as f64 - beta.n_electrons() as f64;
    let constant = 0.25 * two_sz * (two_sz + 2.0) + beta.n_electrons() as f64;
    let mut s2c: Vec<f64> = c.iter().map(|x| constant * x).collect();
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            let Some(k) = space.element(ka, kb) else {
                continue;
            };
            let beta_list = beta.replacements(kb);
            for ra in alpha.replacements(ka) {
                let Some(rb) = beta_list.iter().find(|r| r.p == ra.q && r.q == ra.p) else {
                    continue;
                };
                if ra.target == u32::MAX || rb.target == u32::MAX {
                    continue;
                }
                if let Some(j) = space.element(ra.target as usize, rb.target as usize) {
                    s2c[j] -= f64::from(ra.sign) * f64::from(rb.sign) * c[k];
                }
            }
        }
    }
    s2c
}

/// `c`, a vector of the space over `alpha` and `beta`, embedded in the
/// whole CAS sector over `cas`, the unrestricted sets of the same orbitals
/// and electrons: each determinant of the space at its CAS element, found
/// by its strings' CAS addresses, and zero at every other.
pub(crate) fn embed(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    cas: (&StringSet, &StringSet),
    c: &[f64],
) -> Vec<f64> {
    let mut full = vec![0.0; cas.0.count() * cas.1.count()];
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            if let Some(k) = space.element(ka, kb) {
                let a = cas.0.address(alpha.strings()[ka]).unwrap();
                let b = cas.1.address(beta.strings()[kb]).unwrap();
                full[a * cas.1.count() + b] = c[k];
            }
        }
    }
    full
}

/// The planted miss: `dm2[pq, rs] = (E_qp bra)·P (E_rs ket)` with P the
/// projector onto the space itself, at its own limits and no wider, the
/// intermediate the extended space exists to avoid; `bra` and `ket` the
/// space's vectors [`embed`]ded in `cas`'s full layout, `n⁴` row-major as
/// [`host_trans_rdm3`](super::host_trans_rdm3)'s dm2. It differs from the
/// whole sector's product wherever an intermediate determinant one hop
/// from the space carries weight.
pub(crate) fn host_trans_dm2_within_the_space(
    (alpha, beta, space): (&StringSet, &StringSet, &Space),
    cas: (&StringSet, &StringSet),
    bra: &[f64],
    ket: &[f64],
) -> Vec<f64> {
    let n = cas.0.n_orbitals();
    let nn = n * n;
    let ones = vec![1.0; space.dimension()];
    let inside = embed((alpha, beta, space), cas, &ones);
    let e_bra = super::apply_all(cas.0, cas.1, bra);
    let e_ket = super::apply_all(cas.0, cas.1, ket);
    let mut dm2 = vec![0.0; nn * nn];
    for p in 0..n {
        for q in 0..n {
            for rs in 0..nn {
                dm2[(p * n + q) * nn + rs] = e_bra[q * n + p]
                    .iter()
                    .zip(&e_ket[rs])
                    .zip(&inside)
                    .map(|((x, y), m)| x * y * m)
                    .sum();
            }
        }
    }
    dm2
}
