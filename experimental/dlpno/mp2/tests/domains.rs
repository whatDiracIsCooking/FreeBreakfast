//! `domains`' maps at seeded random inputs (#5530): each check draws
//! [`CASES`] molecules on a random geometry (1 to 6 atoms, each with 1 to 4
//! AOs and 0 to 5 aux functions), LMO and PAO coefficients that decay with
//! the distance from their centre, a random symmetric AO overlap, a
//! positive DOI matrix that decays the same way, a random symmetric pair
//! list holding every diagonal pair, and thresholds log-uniform in
//! [1e-6, 1] (or zero). Every comparison is exact: maps are compared as
//! boolean matrices.
//!
//! The draws are a loop over a fixed-seed `XorShiftRng`; a failure names
//! the case, which the same seed reproduces.

// Entry-by-entry comparisons read as index loops over the dense matrices.
#![allow(clippy::needless_range_loop)]

use fb_dlpno_mp2::domains::{Domains, Inputs};
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// A dense boolean matrix, `d[f][k]`.
type Dense = Vec<Vec<bool>>;

/// The seed every check draws from.
const SEED: u64 = 5530;

/// The cases each check draws.
const CASES: usize = 256;

/// One random molecule's dense inputs.
struct Case {
    nao: usize,
    naux: usize,
    n_occ: usize,
    n_atoms: usize,
    lmo: Vec<f64>,
    pao: Vec<f64>,
    overlap: Vec<f64>,
    doi: Vec<f64>,
    pair_list: SparseMap,
    ao_atoms: Vec<usize>,
    aux_atoms: Vec<usize>,
}

impl Case {
    /// A molecule drawn from `rng`; its pair list holds only the diagonal
    /// pairs when `diagonal`.
    fn draw(rng: &mut XorShiftRng, diagonal: bool) -> Self {
        let n_atoms = rng.random_range(1..=6);
        let xyz: Vec<[f64; 3]> = (0..n_atoms)
            .map(|_| std::array::from_fn(|_| rng.random_range(0.0..10.0)))
            .collect();
        let distance = |a: usize, b: usize| -> f64 {
            (0..3)
                .map(|x| (xyz[a][x] - xyz[b][x]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let mut ao_atoms = Vec::new();
        let mut aux_atoms = Vec::new();
        for a in 0..n_atoms {
            ao_atoms.extend(std::iter::repeat_n(a, rng.random_range(1..=4)));
            aux_atoms.extend(std::iter::repeat_n(a, rng.random_range(0..=5)));
        }
        let (nao, naux) = (ao_atoms.len(), aux_atoms.len());
        let n_occ = rng.random_range(1..=6);
        let length: f64 = rng.random_range(0.5..3.0);
        // The planted decay: a coefficient of a function on atom B centred
        // on atom A is at most exp(-|R_A - R_B| / length).
        let decay = |a: usize, b: usize| (-distance(a, b) / length).exp();
        let centres: Vec<usize> = (0..n_occ).map(|_| rng.random_range(0..n_atoms)).collect();
        let mut lmo = vec![0.0; nao * n_occ];
        let mut doi = vec![0.0; nao * n_occ];
        for i in 0..n_occ {
            for mu in 0..nao {
                let d = decay(centres[i], ao_atoms[mu]);
                lmo[mu + i * nao] = rng.random_range(-1.0..1.0) * d;
                doi[mu + i * nao] = rng.random_range(0.01..1.0) * d;
            }
        }
        let mut pao = vec![0.0; nao * nao];
        let mut overlap = vec![0.0; nao * nao];
        for mu in 0..nao {
            for nu in 0..nao {
                pao[nu + mu * nao] =
                    rng.random_range(-1.0..1.0) * decay(ao_atoms[mu], ao_atoms[nu]);
            }
            overlap[mu + mu * nao] = 1.0;
            for nu in 0..mu {
                let s = rng.random_range(-0.5..0.5) * decay(ao_atoms[mu], ao_atoms[nu]);
                overlap[nu + mu * nao] = s;
                overlap[mu + nu * nao] = s;
            }
        }
        let p: f64 = rng.random_range(0.0..1.0);
        let mut lists: Vec<Vec<usize>> = (0..n_occ).map(|i| vec![i]).collect();
        if !diagonal {
            for i in 0..n_occ {
                for j in 0..i {
                    if rng.random_range(0.0..1.0) < p {
                        lists[i].push(j);
                        lists[j].push(i);
                    }
                }
            }
        }
        let pair_list = SparseMap::from_lists(n_occ, &lists);
        Case {
            nao,
            naux,
            n_occ,
            n_atoms,
            lmo,
            pao,
            overlap,
            doi,
            pair_list,
            ao_atoms,
            aux_atoms,
        }
    }

    fn inputs(&self) -> Inputs<'_> {
        Inputs {
            nao: self.nao,
            n_occ: self.n_occ,
            n_atoms: self.n_atoms,
            lmo: &self.lmo,
            pao: &self.pao,
            overlap: &self.overlap,
            doi: &self.doi,
            pair_list: &self.pair_list,
            ao_atoms: &self.ao_atoms,
            aux_atoms: &self.aux_atoms,
        }
    }

    fn domains(&self, thresholds: &Thresholds) -> Domains {
        Domains::new(&self.inputs(), thresholds)
    }
}

/// Thresholds with `t_cut_c`, `t_cut_do` and `t_cut_mkn` each zero one
/// time in four, else log-uniform in [1e-6, 1].
fn thresholds(rng: &mut XorShiftRng) -> Thresholds {
    let mut draw = || {
        if rng.random_range(0..4) == 0 {
            0.0
        } else {
            10f64.powf(rng.random_range(-6.0..0.0))
        }
    };
    Thresholds {
        t_cut_c: draw(),
        t_cut_do: draw(),
        t_cut_mkn: draw(),
        ..Thresholds::zero()
    }
}

/// Every field of [`Thresholds`], by index, as a place to raise.
const FIELDS: usize = 9;

fn field(t: &mut Thresholds, k: usize) -> &mut f64 {
    match k {
        0 => &mut t.t_cut_pno,
        1 => &mut t.t_cut_do,
        2 => &mut t.t_cut_mkn,
        3 => &mut t.t_cut_c,
        4 => &mut t.t_cut_pre,
        5 => &mut t.t_cut_do_ij,
        6 => &mut t.t_cut_do_pre,
        7 => &mut t.f_cut,
        _ => &mut t.s_cut,
    }
}

/// Every map of `d` with its name.
fn maps(d: &Domains) -> [(&'static str, &SparseMap); 12] {
    [
        ("L(i→μ)", &d.lmo_ao),
        ("L(μ̃→ν)", &d.pao_ao),
        ("L(i→μ̃)", &d.lmo_pao),
        ("L(i→K)", &d.lmo_aux),
        ("L(ij→μ̃)", &d.pair_pao),
        ("L(ij→K)", &d.pair_aux),
        ("L_ext(i→μ̃)", &d.ext_pao),
        ("L_ext(i→K)", &d.ext_aux),
        ("L(K→i)", &d.aux_lmo),
        ("L(K→μ̃)", &d.aux_pao),
        ("L(K→μ)", &d.aux_lmo_ao),
        ("L(K→ν)", &d.aux_pao_ao),
    ]
}

/// The dense matrix of a map.
fn to_dense(m: &SparseMap) -> Dense {
    let mut d = vec![vec![false; m.n_cols()]; m.n_rows()];
    for (f, row) in d.iter_mut().enumerate() {
        for &k in m.row(f) {
            row[k] = true;
        }
    }
    d
}

/// The boolean product `a ⊂ b`, by brute force.
fn product(a: &Dense, b: &Dense, n_cols: usize) -> Dense {
    a.iter()
        .map(|row| {
            (0..n_cols)
                .map(|h| row.iter().zip(b).any(|(&x, b_row)| x && b_row[h]))
                .collect()
        })
        .collect()
}

/// The transpose of a `n_rows × n_cols` dense matrix.
fn transpose(a: &Dense, n_cols: usize) -> Dense {
    (0..n_cols)
        .map(|k| a.iter().map(|row| row[k]).collect())
        .collect()
}

/// The atom rule by brute force: `[f][k]` true when some function on
/// `k`'s atom has `|x[· + f n_cols]| > t`.
fn atom_rule(x: &[f64], n_cols: usize, n_rows: usize, atoms: &[usize], t: f64) -> Dense {
    (0..n_rows)
        .map(|f| {
            (0..n_cols)
                .map(|k| (0..n_cols).any(|l| atoms[l] == atoms[k] && x[l + f * n_cols].abs() > t))
                .collect()
        })
        .collect()
}

#[test]
fn zero_thresholds_fill_every_map() {
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    for case in 0..CASES {
        let c = Case::draw(&mut rng, false);
        let d = c.domains(&Thresholds::zero());
        let n_pairs = d.pairs.len();
        let shapes = [
            (c.n_occ, c.nao),
            (c.nao, c.nao),
            (c.n_occ, c.nao),
            (c.n_occ, c.naux),
            (n_pairs, c.nao),
            (n_pairs, c.naux),
            (c.n_occ, c.nao),
            (c.n_occ, c.naux),
            (c.naux, c.n_occ),
            (c.naux, c.nao),
            (c.naux, c.nao),
            (c.naux, c.nao),
        ];
        for ((name, m), (rows, cols)) in maps(&d).into_iter().zip(shapes) {
            assert_eq!(
                (m.n_rows(), m.n_cols()),
                (rows, cols),
                "case {case}: {name}"
            );
            assert_eq!(m.nnz(), rows * cols, "case {case}: {name} is not full");
        }
    }
}

#[test]
fn raising_one_threshold_never_adds_an_entry() {
    let mut rng = XorShiftRng::seed_from_u64(SEED + 1);
    for case in 0..CASES {
        let c = Case::draw(&mut rng, false);
        let low = thresholds(&mut rng);
        let base = c.domains(&low);
        for k in 0..FIELDS {
            let mut high = low;
            let t = field(&mut high, k);
            *t = if *t == 0.0 {
                10f64.powf(rng.random_range(-6.0..0.0))
            } else {
                *t * rng.random_range(1.0..100.0)
            };
            let raised = c.domains(&high);
            for ((name, a), (_, b)) in maps(&raised).into_iter().zip(maps(&base)) {
                assert_eq!(
                    a.union(b),
                    *b,
                    "case {case}: raising field {k} added to {name}"
                );
            }
        }
    }
}

#[test]
fn every_map_is_its_definition() {
    let mut rng = XorShiftRng::seed_from_u64(SEED + 2);
    for case in 0..CASES {
        let c = Case::draw(&mut rng, false);
        let t = thresholds(&mut rng);
        let d = c.domains(&t);
        let (nao, naux, n_occ) = (c.nao, c.naux, c.n_occ);

        let lmo_ao = atom_rule(&c.lmo, nao, n_occ, &c.ao_atoms, t.t_cut_c);
        let pao_ao = atom_rule(&c.pao, nao, nao, &c.ao_atoms, t.t_cut_c);
        let lmo_pao = atom_rule(&c.doi, nao, n_occ, &c.ao_atoms, t.t_cut_do);
        // The population summed in the module's order, so the comparison
        // with its cutoff is bit-for-bit the module's.
        let lmo_aux: Dense = (0..n_occ)
            .map(|i| {
                let mut q = vec![0.0; c.n_atoms];
                for mu in 0..nao {
                    let mut sc = 0.0;
                    for nu in 0..nao {
                        sc += c.overlap[nu + mu * nao] * c.lmo[nu + i * nao];
                    }
                    q[c.ao_atoms[mu]] += c.lmo[mu + i * nao] * sc;
                }
                (0..naux)
                    .map(|k| q[c.aux_atoms[k]].abs() > t.t_cut_mkn)
                    .collect()
            })
            .collect();
        let pairs = to_dense(&c.pair_list);
        let mut expected_pairs = Vec::new();
        for i in 0..n_occ {
            for j in i..n_occ {
                if pairs[i][j] {
                    expected_pairs.push([i, j]);
                }
            }
        }
        assert_eq!(d.pairs, expected_pairs, "case {case}: the pairs");
        for (p, &[i, j]) in expected_pairs.iter().enumerate() {
            assert_eq!(d.pair(i, j), Some(p), "case {case}: pair ({i}, {j})");
            assert_eq!(d.pair(j, i), Some(p), "case {case}: pair ({j}, {i})");
        }
        let pair_union = |m: &Dense, n: usize| -> Dense {
            expected_pairs
                .iter()
                .map(|&[i, j]| (0..n).map(|k| m[i][k] || m[j][k]).collect())
                .collect()
        };
        let extended = |m: &Dense, n: usize| -> Dense {
            (0..n_occ)
                .map(|i| {
                    (0..n)
                        .map(|k| (0..n_occ).any(|j| pairs[i][j] && (m[i][k] || m[j][k])))
                        .collect()
                })
                .collect()
        };
        let ext_pao = extended(&lmo_pao, nao);
        let ext_aux = extended(&lmo_aux, naux);
        let aux_lmo = transpose(&ext_aux, naux);
        let aux_pao = product(&aux_lmo, &ext_pao, nao);
        let expected = [
            lmo_ao.clone(),
            pao_ao.clone(),
            lmo_pao.clone(),
            lmo_aux.clone(),
            pair_union(&lmo_pao, nao),
            pair_union(&lmo_aux, naux),
            ext_pao,
            ext_aux,
            aux_lmo.clone(),
            aux_pao.clone(),
            product(&aux_lmo, &lmo_ao, nao),
            product(&aux_pao, &pao_ao, nao),
        ];
        for ((name, m), e) in maps(&d).into_iter().zip(expected) {
            assert_eq!(to_dense(m), e, "case {case}: {name}");
        }
    }
}

#[test]
fn every_map_is_closed_under_atoms() {
    let mut rng = XorShiftRng::seed_from_u64(SEED + 3);
    for case in 0..CASES {
        let c = Case::draw(&mut rng, false);
        let d = c.domains(&thresholds(&mut rng));
        // Each map's column atoms, or none for the LMO columns of L(K→i).
        let column_atoms = [
            Some(&c.ao_atoms),
            Some(&c.ao_atoms),
            Some(&c.ao_atoms),
            Some(&c.aux_atoms),
            Some(&c.ao_atoms),
            Some(&c.aux_atoms),
            Some(&c.ao_atoms),
            Some(&c.aux_atoms),
            None,
            Some(&c.ao_atoms),
            Some(&c.ao_atoms),
            Some(&c.ao_atoms),
        ];
        for ((name, m), atoms) in maps(&d).into_iter().zip(column_atoms) {
            let Some(atoms) = atoms else { continue };
            let dense = to_dense(m);
            for (f, row) in dense.iter().enumerate() {
                for k in 0..row.len() {
                    for l in 0..row.len() {
                        if atoms[k] == atoms[l] {
                            assert_eq!(
                                row[k], row[l],
                                "case {case}: {name} row {f} splits an atom"
                            );
                        }
                    }
                }
            }
        }
        // The maps from aux functions: an atom's functions share one row.
        for (name, m) in &maps(&d)[8..] {
            for k in 0..c.naux {
                for l in 0..c.naux {
                    if c.aux_atoms[k] == c.aux_atoms[l] {
                        assert_eq!(m.row(k), m.row(l), "case {case}: {name} splits an atom");
                    }
                }
            }
        }
    }
}

#[test]
fn extended_domains_hold_their_own_and_equal_it_at_diagonal_pairs() {
    let mut rng = XorShiftRng::seed_from_u64(SEED + 4);
    for case in 0..CASES {
        let diagonal = case % 2 == 0;
        let c = Case::draw(&mut rng, diagonal);
        let d = c.domains(&thresholds(&mut rng));
        for (name, own, ext) in [("μ̃", &d.lmo_pao, &d.ext_pao), ("K", &d.lmo_aux, &d.ext_aux)] {
            assert_eq!(
                ext.union(own),
                *ext,
                "case {case}: L_ext(i→{name}) misses L(i→{name})"
            );
            if diagonal {
                assert_eq!(ext, own, "case {case}: L_ext(i→{name}) at diagonal pairs");
            }
        }
    }
}
