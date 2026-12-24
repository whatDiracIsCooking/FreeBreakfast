//! The three-index Coulomb integrals `(μν|K)` on the host, shaped for the
//! sparse transformation: one aux shell `K` at a time, over a caller's
//! list of AO shells for `μ` and another for `ν` (paper I, Scheme 1,
//! lines 3–7). `notes/eri3.md` is the account.
//!
//! - [`Eri3::new`]: the two sets' shells, read once.
//! - [`Eri3::block`]: `I_K(μ, ν)` for every function of aux shell `K`, over
//!   the two lists, dense.
//! - [`Eri3::dense`]: every aux shell over every AO shell, the
//!   `nao × nao × naux` tensor, for tests: [`Eri3::block`] with full lists,
//!   shell by shell, so a block is bitwise its slice.
//! - [`BlockSource`]: a three-index tensor read by such blocks, which is
//!   all the sparse transformation and its adjoint ask of one: [`Eri3`],
//!   its integrals computed on the call, or [`PackedTensor`], a stored
//!   tensor such as a derivative of the integrals.
//!
//! **The integral** (McMurchie–Davidson; Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9). For primitives `a` on `A`, `b` on
//! `B` (`p = a + b` at `P`) and `c` on `C`:
//!
//! ```text
//! (ab|c) = 2 π^(5/2) / (p c sqrt(p + c))
//!          Σ_tuv E^ab_tuv Σ_τνφ (-1)^(τ+ν+φ) E^c_τνφ R_{t+τ, u+ν, v+φ}(α, P - C)
//! ```
//!
//! with `α = p c / (p + c)`. `E^ab` is the pair's Hermite expansion, the
//! two-centre recursion (Helgaker 9.5.6–7) per Cartesian direction, and
//! `R_tuv` the Hermite Coulomb integrals from the Boys function
//! `F_n(α |P - C|²)` by the usual recursion (9.9.18–20). The aux function is
//! taken directly in its solid harmonics: a column of the shell's
//! Cartesian-to-spherical block ([`SolidHarmonics`]) is a harmonic
//! polynomial `H` of degree `l`, and Hobson's theorem gives
//! `H(r - C) exp(-c |r - C|²) = H(∇_C) exp(-c |r - C|²) / (2c)^l`: only the
//! Hermite Gaussians of order `l` enter, with `H`'s own coefficients
//! (`fb-integrals-host`'s `df_metric`, "Directly spherical", the same
//! route). The AO pair is formed Cartesian and carried to its solid
//! harmonics by the two shells' columns at the end of each shell triple.
//!
//! **Why written here.** `fb-integrals-host` builds the metric `(K|L)` and
//! V from a Boys function (`boys`), a Hermite expansion and a table of
//! Hermite Coulomb integrals (`hermite`) and shell data (`shells`), all
//! three private modules; nothing three-index is public. So this module
//! writes the recursions and its own Boys function, and reaches the tree's
//! harmonics through `fb-basis`'s public [`SolidHarmonics`].
//!
//! **What it does not do.** No screening and no permutational symmetry: the
//! callers' lists are the sparsity, and `(μν|K)` is computed for `μ`, `ν`
//! as listed, both orders. One rayon task per pair of listed shells, on
//! the pool the call is made in.

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_host_scf::three_center::pair_count;
use rayon::prelude::*;

/// `2 π^(5/2)`, the Coulomb integral's constant.
const TWO_PI_POW_5_2: f64 = 2.0 * 17.493_418_327_624_862;

/// One shell as the loops read it.
#[derive(Clone, Debug)]
struct ShellData {
    /// The angular momentum.
    l: usize,
    /// The centre, bohr.
    center: [f64; 3],
    /// `(exponent, coefficient)` per primitive, the coefficients as the
    /// basis holds them.
    primitives: Vec<(f64, f64)>,
}

impl ShellData {
    /// Every shell of `basis`, in order.
    fn all(basis: &BasisSet) -> Vec<ShellData> {
        basis
            .shells()
            .iter()
            .map(|shell: &Shell| {
                let c = shell.center();
                ShellData {
                    l: shell.angular_momentum() as usize,
                    center: [c.x, c.y, c.z],
                    primitives: shell
                        .primitives()
                        .iter()
                        .map(|p| (p.exponent, p.coefficient))
                        .collect(),
                }
            })
            .collect()
    }

    /// The spherical function count, `2l + 1`.
    fn nsph(&self) -> usize {
        2 * self.l + 1
    }
}

/// The two sets' shells, read once, and the solid harmonics of every
/// momentum either holds: what [`Eri3::block`] is called on, aux shell by
/// aux shell.
#[derive(Clone, Debug)]
pub struct Eri3 {
    /// The orbital basis's shells.
    orbital: Vec<ShellData>,
    /// The fitting set's shells.
    aux: Vec<ShellData>,
    /// [`SolidHarmonics`] at index `l`, through the larger of the two sets'
    /// highest momenta.
    harmonics: Vec<SolidHarmonics>,
    /// The orbital functions.
    nao: usize,
    /// The fitting functions.
    naux: usize,
}

impl Eri3 {
    /// The integrals of the orbital basis `basis` against the fitting set
    /// `aux`, both placed and primitive-normalized as
    /// [`crate::molecules::TestMolecule`] gives them; coefficients are used
    /// as the sets hold them.
    #[must_use]
    pub fn new(basis: &BasisSet, aux: &BasisSet) -> Eri3 {
        let orbital = ShellData::all(basis);
        let aux_shells = ShellData::all(aux);
        let l_max = orbital
            .iter()
            .chain(&aux_shells)
            .map(|s| s.l)
            .max()
            .unwrap_or(0);
        Eri3 {
            orbital,
            aux: aux_shells,
            harmonics: (0..=l_max as i32).map(SolidHarmonics::new).collect(),
            nao: basis.nao_sphe() as usize,
            naux: aux.nao_sphe() as usize,
        }
    }

    /// The orbital basis's spherical function count.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The fitting set's spherical function count.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// The orbital functions of the AO shells `shells`, in their order: a
    /// list's side of [`Eri3::block`].
    #[debug_requires(
        shells.iter().all(|&s| s < self.orbital.len()),
        "every shell is one of the orbital basis's"
    )]
    #[must_use]
    pub fn functions(&self, shells: &[usize]) -> usize {
        shells.iter().map(|&s| self.orbital[s].nsph()).sum()
    }

    /// `I_K(μ, ν) = (μν|K)` for every function `K` of aux shell `k`, `μ`
    /// over the functions of the AO shells `mu` and `ν` over those of
    /// `nu`, each list's shells in the caller's order and each shell's
    /// functions in the tree's: `n_μ × n_ν × (2 l_k + 1)`, column-major,
    /// `(i, j, m)` at `i + n_μ (j + n_ν m)`, `n_μ` and `n_ν` the lists'
    /// [`Eri3::functions`]. Every shell pair of the two lists is computed,
    /// one rayon task each; a shell may sit in both lists, and in any
    /// order.
    #[debug_requires(k < self.aux.len(), "k is one of the fitting set's shells")]
    #[debug_requires(
        mu.iter().all(|&s| s < self.orbital.len()),
        "every μ shell is one of the orbital basis's"
    )]
    #[debug_requires(
        nu.iter().all(|&s| s < self.orbital.len()),
        "every ν shell is one of the orbital basis's"
    )]
    #[must_use]
    pub fn block(&self, k: usize, mu: &[usize], nu: &[usize]) -> Vec<f64> {
        let aux = &self.aux[k];
        let starts = |list: &[usize]| -> Vec<usize> {
            list.iter()
                .scan(0, |at, &s| {
                    let start = *at;
                    *at += self.orbital[s].nsph();
                    Some(start)
                })
                .collect()
        };
        let (mu_start, nu_start) = (starts(mu), starts(nu));
        let (n_mu, n_nu) = (self.functions(mu), self.functions(nu));
        let pairs: Vec<(usize, usize)> = (0..nu.len())
            .flat_map(|j| (0..mu.len()).map(move |i| (i, j)))
            .collect();
        let blocks: Vec<Vec<f64>> = pairs
            .par_iter()
            .map_init(
                || Scratch::new(self.harmonics.len() - 1),
                |scratch, &(i, j)| {
                    triple(
                        &self.orbital[mu[i]],
                        &self.orbital[nu[j]],
                        aux,
                        &self.harmonics,
                        scratch,
                    )
                },
            )
            .collect();
        let mut out = vec![0.0; n_mu * n_nu * aux.nsph()];
        for (&(i, j), block) in pairs.iter().zip(&blocks) {
            let (na, nb) = (self.orbital[mu[i]].nsph(), self.orbital[nu[j]].nsph());
            for m in 0..aux.nsph() {
                for b in 0..nb {
                    let to = mu_start[i] + n_mu * (nu_start[j] + b + n_nu * m);
                    let from = na * (b + nb * m);
                    out[to..to + na].copy_from_slice(&block[from..from + na]);
                }
            }
        }
        out
    }

    /// The whole tensor `(μν|K)`, `nao × nao × naux`, column-major, `(μ, ν,
    /// K)` at `μ + nao (ν + nao K)`: [`Eri3::block`] over every AO shell for
    /// both lists, one aux shell after another, each block the tensor's
    /// slab at the shell's first function.
    #[must_use]
    pub fn dense(&self) -> Vec<f64> {
        let all: Vec<usize> = (0..self.orbital.len()).collect();
        let mut out = Vec::with_capacity(self.nao * self.nao * self.naux);
        for k in 0..self.aux.len() {
            out.extend(self.block(k, &all, &all));
        }
        out
    }
}

/// A three-index tensor `X(μν|K)`, symmetric in `μ` and `ν`, over an
/// orbital basis's AOs and a fitting set's functions, read a shell block at
/// a time.
pub trait BlockSource: std::fmt::Debug + Sync {
    /// The orbital basis's spherical function count.
    fn nao(&self) -> usize;

    /// The fitting set's spherical function count.
    fn naux(&self) -> usize;

    /// `X(μν|K)` for every function `K` of aux shell `k`, `μ` over the
    /// functions of the AO shells `mu_shells` and `ν` over those of
    /// `nu_shells`, in [`Eri3::block`]'s layout.
    fn block(&self, k: usize, mu_shells: &[usize], nu_shells: &[usize]) -> Vec<f64>;
}

impl BlockSource for Eri3 {
    fn nao(&self) -> usize {
        Eri3::nao(self)
    }

    fn naux(&self) -> usize {
        Eri3::naux(self)
    }

    fn block(&self, k: usize, mu_shells: &[usize], nu_shells: &[usize]) -> Vec<f64> {
        Eri3::block(self, k, mu_shells, nu_shells)
    }
}

/// A stored tensor in `fb_host_scf::three_center::tensor_into`'s layout:
/// `X(μν|K)`, `ν <= μ`, at `lower_index(μ, ν) * naux + K`.
#[derive(Clone, Debug)]
pub struct PackedTensor<'a> {
    /// `npairs × naux`.
    values: &'a [f64],
    /// The first function of each AO shell, then `nao`.
    orbital: Vec<usize>,
    /// The first function of each aux shell, then `naux`.
    aux: Vec<usize>,
}

impl<'a> PackedTensor<'a> {
    /// The tensor `values` over the orbital basis `basis` and the fitting
    /// set `aux`, both read only for their shell layout.
    #[debug_requires(
        eq!(
            values.len(),
            pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize
        ),
        "values is npairs × naux"
    )]
    #[must_use]
    pub fn new(basis: &BasisSet, aux: &BasisSet, values: &'a [f64]) -> PackedTensor<'a> {
        let offsets = |set: &BasisSet| -> Vec<usize> {
            (0..set.nshells())
                .map(|s| set.ao_offset_sphe(s) as usize)
                .chain([set.nao_sphe() as usize])
                .collect()
        };
        PackedTensor {
            values,
            orbital: offsets(basis),
            aux: offsets(aux),
        }
    }

    /// The functions of the AO shells `shells`, in their order.
    fn functions(&self, shells: &[usize]) -> Vec<usize> {
        shells
            .iter()
            .flat_map(|&s| self.orbital[s]..self.orbital[s + 1])
            .collect()
    }
}

impl BlockSource for PackedTensor<'_> {
    fn nao(&self) -> usize {
        self.orbital[self.orbital.len() - 1]
    }

    fn naux(&self) -> usize {
        self.aux[self.aux.len() - 1]
    }

    fn block(&self, k: usize, mu_shells: &[usize], nu_shells: &[usize]) -> Vec<f64> {
        let (mu, nu) = (self.functions(mu_shells), self.functions(nu_shells));
        let (naux, k0, nk) = (self.naux(), self.aux[k], self.aux[k + 1] - self.aux[k]);
        let pairs = mu.len() * nu.len();
        let mut out = vec![0.0; pairs * nk];
        for (j, &n) in nu.iter().enumerate() {
            for (i, &m) in mu.iter().enumerate() {
                let from = lower_index(m.max(n), m.min(n)) * naux + k0;
                for (q, &x) in self.values[from..from + nk].iter().enumerate() {
                    out[i + mu.len() * j + pairs * q] = x;
                }
            }
        }
        out
    }
}

/// What one rayon job builds a shell triple in.
struct Scratch {
    /// `E^ij_t` of one primitive pair, per Cartesian direction, at
    /// `(i * (lb + 1) + j) * (la + lb + 1) + t`.
    e: [Vec<f64>; 3],
    /// The Hermite Coulomb integrals `R^n_tuv`, every level `n`.
    r: Vec<f64>,
    /// The Boys values `F_0..F_L`.
    f: Vec<f64>,
    /// One primitive pair's sum over the aux primitives of the aux
    /// harmonics' `R`, at `(m * d + t) * d + u) * d + v`, `d = la + lb + 1`.
    h: Vec<f64>,
    /// The Cartesian block of the AO pair, `(ia, ib, m)` at
    /// `ia + ncart_a (ib + ncart_b m)`.
    cart: Vec<f64>,
}

impl Scratch {
    /// Scratch for shells through momentum `l_max`.
    fn new(l_max: usize) -> Scratch {
        let side = l_max + 1;
        let order = 3 * l_max;
        let d = 2 * l_max + 1;
        let ncart = side * (side + 1) / 2;
        let nsph = 2 * l_max + 1;
        Scratch {
            e: std::array::from_fn(|_| vec![0.0; side * side * d]),
            r: vec![0.0; (order + 1).pow(4)],
            f: vec![0.0; order + 1],
            h: vec![0.0; nsph * d * d * d],
            cart: vec![0.0; ncart * ncart * nsph],
        }
    }
}

/// The spherical block `(ab|k)` of one shell triple, `(ia, ib, m)` at
/// `ia + nsph_a (ib + nsph_b m)`.
fn triple(
    a: &ShellData,
    b: &ShellData,
    k: &ShellData,
    harmonics: &[SolidHarmonics],
    scratch: &mut Scratch,
) -> Vec<f64> {
    let (va, vb, vk) = (&harmonics[a.l], &harmonics[b.l], &harmonics[k.l]);
    let (la, lb, lk) = (a.l, b.l, k.l);
    let l_ab = la + lb;
    let order = l_ab + lk;
    let d = l_ab + 1;
    let (nca, ncb, nk) = (va.ncart(), vb.ncart(), vk.nsph());
    let Scratch { e, r, f, h, cart } = scratch;
    let cart = &mut cart[..nca * ncb * nk];
    cart.fill(0.0);
    let h = &mut h[..nk * d * d * d];
    let sign = if lk.is_multiple_of(2) { 1.0 } else { -1.0 };
    let ab: [f64; 3] = std::array::from_fn(|x| a.center[x] - b.center[x]);
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            let p = ea + eb;
            let mu = ea * eb / p;
            let pc: [f64; 3] =
                std::array::from_fn(|x| (ea * a.center[x] + eb * b.center[x]) / p - k.center[x]);
            for x in 0..3 {
                let pa = -eb / p * ab[x];
                let pb = ea / p * ab[x];
                hermite_pair(la, lb, p, (-mu * ab[x] * ab[x]).exp(), pa, pb, &mut e[x]);
            }
            h.fill(0.0);
            for &(ec, cc) in &k.primitives {
                let alpha = p * ec / (p + ec);
                hermite_coulomb(order, alpha, pc, f, r);
                let scale = sign * TWO_PI_POW_5_2 / (p * ec * (p + ec).sqrt()) * cc
                    / (2.0 * ec).powi(lk as i32);
                for m in 0..nk {
                    let hm = &mut h[m * d * d * d..(m + 1) * d * d * d];
                    for term in vk.column(m) {
                        let (tt, uu) = (term.t, term.u);
                        let vv = lk - tt - uu;
                        let w = scale * term.c;
                        for t in 0..=l_ab {
                            for u in 0..=l_ab - t {
                                for v in 0..=l_ab - t - u {
                                    let at = (t * d + u) * d + v;
                                    hm[at] = w.mul_add(
                                        r[r_index(order, 0, t + tt, u + uu, v + vv)],
                                        hm[at],
                                    );
                                }
                            }
                        }
                    }
                }
            }
            let c_ab = ca * cb;
            let width = l_ab + 1;
            for (ib, &[l, mm, n]) in vb.powers().iter().enumerate() {
                for (ia, &[i, j, kk]) in va.powers().iter().enumerate() {
                    let ex = &e[0][(i * (lb + 1) + l) * width..][..=i + l];
                    let ey = &e[1][(j * (lb + 1) + mm) * width..][..=j + mm];
                    let ez = &e[2][(kk * (lb + 1) + n) * width..][..=kk + n];
                    for m in 0..nk {
                        let hm = &h[m * d * d * d..(m + 1) * d * d * d];
                        let mut sum = 0.0;
                        for (t, &ext) in ex.iter().enumerate() {
                            for (u, &eyu) in ey.iter().enumerate() {
                                let exy = ext * eyu;
                                let row = &hm[(t * d + u) * d..];
                                for (v, &ezv) in ez.iter().enumerate() {
                                    sum = (exy * ezv).mul_add(row[v], sum);
                                }
                            }
                        }
                        let at = ia + nca * (ib + ncb * m);
                        cart[at] = c_ab.mul_add(sum, cart[at]);
                    }
                }
            }
        }
    }
    let (nsa, nsb) = (va.nsph(), vb.nsph());
    let mut out = vec![0.0; nsa * nsb * nk];
    for m in 0..nk {
        for sb in 0..nsb {
            for sa in 0..nsa {
                let mut sum = 0.0;
                for tb in vb.column(sb) {
                    for ta in va.column(sa) {
                        sum =
                            (ta.c * tb.c).mul_add(cart[ta.index + nca * (tb.index + ncb * m)], sum);
                    }
                }
                out[sa + nsa * (sb + nsb * m)] = sum;
            }
        }
    }
    out
}

/// The two-centre Hermite expansion of one Cartesian direction,
/// `x_A^i x_B^j exp(-μ X_AB²) = Σ_t E^ij_t Λ_t`, `i <= la`, `j <= lb`,
/// into `e` at `(i * (lb + 1) + j) * (la + lb + 1) + t` (Helgaker 9.5.6–7):
/// `E^00_0 = exp(-μ X_AB²)`, then
/// `E^{i+1,j}_t = E^ij_{t-1} / 2p + X_PA E^ij_t + (t + 1) E^ij_{t+1}` and
/// the same in `j` with `X_PB`.
fn hermite_pair(la: usize, lb: usize, p: f64, e00: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let w = la + lb + 1;
    let at = |i: usize, j: usize, t: usize| (i * (lb + 1) + j) * w + t;
    let half = 0.5 / p;
    e[..(la + 1) * (lb + 1) * w].fill(0.0);
    e[at(0, 0, 0)] = e00;
    let step = |e: &mut [f64], from: usize, to: usize, n: usize, x: f64| {
        // `from` holds an expansion of degree `n`; `to` gets degree `n + 1`.
        for t in 0..=n + 1 {
            let lower = if t > 0 { half * e[from + t - 1] } else { 0.0 };
            let same = if t <= n { x * e[from + t] } else { 0.0 };
            let upper = if t < n {
                (t + 1) as f64 * e[from + t + 1]
            } else {
                0.0
            };
            e[to + t] = lower + same + upper;
        }
    };
    for i in 0..la {
        step(e, at(i, 0, 0), at(i + 1, 0, 0), i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, at(i, j, 0), at(i, j + 1, 0), i + j, pb);
        }
    }
}

/// The place of `R^n_tuv` in [`hermite_coulomb`]'s table of order `order`.
fn r_index(order: usize, n: usize, t: usize, u: usize, v: usize) -> usize {
    let d = order + 1;
    ((n * d + t) * d + u) * d + v
}

/// The Hermite Coulomb integrals `R^n_tuv(α, R)`, `t + u + v <= order - n`,
/// into `r` at [`r_index`] (Helgaker 9.9.18–20): `R^n_000 = (-2α)^n
/// F_n(α |R|²)`, then `R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X R^{n+1}_tuv`
/// and the same in `u` and `v`. The integrals are level `n = 0`.
fn hermite_coulomb(order: usize, alpha: f64, rpc: [f64; 3], f: &mut [f64], r: &mut [f64]) {
    let x = alpha * (rpc[0] * rpc[0] + rpc[1] * rpc[1] + rpc[2] * rpc[2]);
    let f = &mut f[..=order];
    boys(x, f);
    let mut power = 1.0;
    for (n, &fn_) in f.iter().enumerate() {
        r[r_index(order, n, 0, 0, 0)] = power * fn_;
        power *= -2.0 * alpha;
    }
    for n in (0..order).rev() {
        let top = order - n;
        for t in 0..=top {
            for u in 0..=top - t {
                for v in 0..=top - t - u {
                    if t + u + v == 0 {
                        continue;
                    }
                    let value = if t > 0 {
                        let lower = if t > 1 {
                            (t - 1) as f64 * r[r_index(order, n + 1, t - 2, u, v)]
                        } else {
                            0.0
                        };
                        rpc[0].mul_add(r[r_index(order, n + 1, t - 1, u, v)], lower)
                    } else if u > 0 {
                        let lower = if u > 1 {
                            (u - 1) as f64 * r[r_index(order, n + 1, t, u - 2, v)]
                        } else {
                            0.0
                        };
                        rpc[1].mul_add(r[r_index(order, n + 1, t, u - 1, v)], lower)
                    } else {
                        let lower = if v > 1 {
                            (v - 1) as f64 * r[r_index(order, n + 1, t, u, v - 2)]
                        } else {
                            0.0
                        };
                        rpc[2].mul_add(r[r_index(order, n + 1, t, u, v - 1)], lower)
                    };
                    r[r_index(order, n, t, u, v)] = value;
                }
            }
        }
    }
}

/// Where [`boys`] leaves the series for `erf` and the upward recursion.
const BOYS_FAR: f64 = 30.0;

/// The Boys function `F_n(x) = ∫_0^1 t^(2n) exp(-x t²) dt` for
/// `n = 0..f.len()`, into `f`.
///
/// Below [`BOYS_FAR`], the series `F_N(x) = exp(-x) Σ_k (2x)^k /
/// ((2N+1)(2N+3)…(2N+2k+1))` (all terms positive) to the last bit, then
/// down, `F_{n-1} = (2x F_n + exp(-x)) / (2n - 1)`, which is stable. From
/// it on, `F_0 = sqrt(π/x) erf(sqrt x) / 2` and up,
/// `F_{n+1} = ((2n+1) F_n - exp(-x)) / 2x`, stable there: `exp(-x)` is
/// under 1e-13 and each step divides by `2x / (2n + 1) > 1` for the orders
/// this module reaches.
fn boys(x: f64, f: &mut [f64]) {
    if x < BOYS_FAR {
        boys_series(x, f);
    } else {
        boys_far(x, f);
    }
}

/// [`boys`] below [`BOYS_FAR`]: the series at the top order, then down.
fn boys_series(x: f64, f: &mut [f64]) {
    let top = f.len() - 1;
    let ex = (-x).exp();
    let mut term = 1.0 / (2 * top + 1) as f64;
    let mut sum = term;
    let mut k = 0;
    while term > f64::EPSILON * 0.25 * sum {
        k += 1;
        term *= 2.0 * x / (2 * top + 2 * k + 1) as f64;
        sum += term;
    }
    f[top] = ex * sum;
    for n in (1..=top).rev() {
        f[n - 1] = 2.0f64.mul_add(x * f[n], ex) / (2 * n - 1) as f64;
    }
}

/// [`boys`] from [`BOYS_FAR`] on: `erf`, then up.
fn boys_far(x: f64, f: &mut [f64]) {
    let top = f.len() - 1;
    let ex = (-x).exp();
    f[0] = 0.5 * (std::f64::consts::PI / x).sqrt() * libm::erf(x.sqrt());
    for n in 0..top {
        f[n + 1] = ((2 * n + 1) as f64).mul_add(f[n], -ex) / (2.0 * x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Boys function on both sides of [`BOYS_FAR`] against Simpson's
    /// rule on its integral over 100 000 panels (error under 1e-18
    /// relative at these orders and arguments), at 1e-13 relative.
    #[test]
    fn boys_matches_its_integral() {
        for x in [0.0, 1e-3, 0.7, 5.0, 17.0, 29.9, 30.1, 45.0] {
            let mut f = [0.0; 9];
            boys(x, &mut f);
            for (n, &got) in f.iter().enumerate() {
                let panels = 100_000;
                let h = 1.0 / f64::from(panels);
                let g = |t: f64| t.powi(2 * n as i32) * (-x * t * t).exp();
                let inner: f64 = (1..panels)
                    .map(|i| {
                        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
                        weight * g(f64::from(i) * h)
                    })
                    .sum();
                let want = (g(0.0) + inner + g(1.0)) * h / 3.0;
                assert!(
                    (got - want).abs() <= 1e-13 * want,
                    "F_{n}({x}) = {got:e}, Simpson {want:e}"
                );
            }
        }
    }

    /// The two branches agree where they meet, and well either side of it.
    #[test]
    fn boys_branches_agree_around_the_switch() {
        for x in [20.0, 25.0, 30.0, 35.0, 40.0] {
            let (mut series, mut far) = ([0.0; 9], [0.0; 9]);
            boys_series(x, &mut series);
            boys_far(x, &mut far);
            for (n, (s, f)) in series.iter().zip(&far).enumerate() {
                assert!((s - f).abs() <= 1e-14 * s, "F_{n}({x}): {s:e} vs {f:e}");
            }
        }
    }
}
