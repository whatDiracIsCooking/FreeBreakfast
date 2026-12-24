//! The LMOs near the active space, one virtual space for them, and their
//! integrals (#6321).
//!
//! A [`Region`] is a set R of LMOs and the active orbitals as one small dense
//! problem: a virtual basis, the fitted `B = L⁻¹ (K|pq)` over every orbital
//! of it, and the matrices the generated equations (`crate::plan`) are run
//! with,
//!
//! ```text
//! f_active = Σ_tu γ⁰_tu [(pq|tu) − ½ (pt|uq)]
//! h        = F⁰ − Σ_{k∈R} [2 (pq|kk) − (pk|kq)] − f_active
//! ```
//!
//! made of the region's own `B`. So `h` has the field of every doubly
//! occupied orbital that is not in R, the frozen and the other LMOs, and with
//! the region's own closed-shell field and `f_active` it is F⁰, whatever the
//! lists cut.
//!
//! [`Regions`] is what they are cut from, made once a molecule. Which LMOs
//! are taken is the caller's choice. Arrays are column-major and in hartree;
//! the region's orbitals are its LMOs, the active ones and the virtual ones,
//! in this order. `notes/region.md` is the account.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::linalg::{add, cholesky, matmul, solve_lower, transposed};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_mp2::doi::{self, doi};
use fb_dlpno_mp2::domains::{Domains, Inputs};
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::local_fit::metric_block;
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::{function_shells, shells_covering};
use rayon::prelude::*;

use crate::plan::Space;
use crate::reference::Casscf;

/// The columns one task takes. Fixed, so that no result depends on the
/// number of threads.
const COLUMNS: usize = 64;

/// What the regions of one molecule are cut from.
#[derive(Clone, Debug)]
pub struct Regions<'a> {
    pub(crate) casscf: &'a Casscf,
    /// `DOI(μ̃, t)` of the PAOs and the active orbitals, `nao × n_active`.
    pub(crate) doi_pao: Vec<f64>,
    /// The PAO, AO and fitting domains of each LMO and then of each active
    /// orbital. Its pair list is the diagonal.
    domains: Domains,
    integrals: Eri3,
    held: Held,
    s_cut: f64,
}

/// AO integrals that are kept.
#[derive(Clone, Debug, Default)]
struct Held {
    /// Sorted.
    aos: Vec<usize>,
    /// `(K|μν)` over `aos` by the shell of K, `aos × aos` a function.
    blocks: BTreeMap<usize, Vec<f64>>,
}

/// What the integrals of some LMOs' region are summed over.
struct Lists {
    /// The members and the active orbitals, as rows of the maps.
    occupied: Vec<usize>,
    paos: Vec<usize>,
    aos: Vec<usize>,
    aux: Vec<usize>,
}

/// Some LMOs and the active orbitals as one dense problem. A matrix or a
/// tensor over "every orbital" has the region's LMOs, active and virtual
/// orbitals in this order, [`Region::n`] in all.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    /// R, sorted.
    pub members: Vec<usize>,
    /// The active orbitals.
    pub n_active: usize,
    /// The virtual orbitals: the domain's quasi-canonical PAOs, so their Fock
    /// block is diagonal.
    pub virtuals: Virtuals,
    /// The AOs the integrals are summed over, sorted.
    pub aos: Vec<usize>,
    /// The fitting domain, sorted.
    pub aux: Vec<usize>,
    /// Every orbital in the AOs, `nao × n`.
    pub coefficients: Vec<f64>,
    /// F⁰ over every orbital, `n × n`.
    pub fock: Vec<f64>,
    /// `h`: the one-electron matrix and the field of every doubly occupied
    /// orbital outside R, `n × n`.
    pub h: Vec<f64>,
    /// The active electrons' field at γ⁰, `n × n`.
    pub f_active: Vec<f64>,
    /// `B^K_pq` at `K + naux (p + n q)` over every orbital, symmetric in p
    /// and q.
    pub b: Vec<f64>,
}

impl<'a> Regions<'a> {
    /// The domains of `casscf`'s LMOs and active orbitals at `t_cut_do`,
    /// `t_cut_mkn` and `t_cut_c` of `thresholds`: the LMOs' are the ones the
    /// closed-shell part takes there. `molecule` is `casscf`'s.
    ///
    /// # Errors
    ///
    /// Thresholds that leave an orbital without PAOs or fitting functions, or
    /// a grid that cannot be built.
    #[debug_requires(
        eq!(molecule.atoms().len(), casscf.orbitals.n_atoms()),
        "the molecule is the reference's"
    )]
    pub fn new(
        casscf: &'a Casscf,
        molecule: &Molecule,
        thresholds: &Thresholds,
    ) -> Result<Regions<'a>> {
        let orbitals = &casscf.orbitals;
        let grid = doi::grid(molecule)?;
        let doi_pao = doi(
            &orbitals.basis,
            &grid.points,
            &grid.weights,
            &orbitals.paos.coefficients,
            &casscf.active,
        );
        let n = casscf.active.len() / orbitals.nao() + orbitals.n_lmo();
        let alone: Vec<[usize; 1]> = (0..n).map(|i| [i]).collect();
        let domains = Domains::new(
            &Inputs {
                nao: orbitals.nao(),
                n_occ: n,
                n_atoms: orbitals.n_atoms(),
                lmo: &[&orbitals.lmos.coefficients[..], &casscf.active].concat(),
                pao: &orbitals.paos.coefficients,
                overlap: &orbitals.reference.s,
                doi: &[&orbitals.doi_pao[..], &doi_pao].concat(),
                pair_list: &SparseMap::from_lists(n, &alone),
                ao_atoms: &orbitals.ao_atoms,
                aux_atoms: &orbitals.aux_atoms,
            },
            thresholds,
        );
        for (name, map) in [
            ("t_cut_do", &domains.lmo_pao),
            ("t_cut_mkn", &domains.lmo_aux),
        ] {
            if let Some(i) = (0..n).find(|&i| map.row(i).is_empty()) {
                return Err(Error::config(format!(
                    "{name} leaves orbital {i} of the {} LMOs and the active orbitals an empty \
                     domain",
                    orbitals.n_lmo()
                )));
            }
        }
        Ok(Regions {
            casscf,
            doi_pao,
            domains,
            integrals: Eri3::new(&orbitals.basis, &orbitals.aux),
            held: Held::default(),
            s_cut: thresholds.s_cut,
        })
    }

    /// These, holding the AO integrals of `members`' region, `naos² naux`
    /// numbers: the region of any part of them is then made from those, with
    /// the same bits. For a caller that asks for many.
    #[debug_requires(
        members.iter().all(|&i| i < self.casscf.orbitals.n_lmo()),
        "every member is an LMO"
    )]
    #[must_use]
    pub fn holding(&self, members: &[usize]) -> Regions<'a> {
        let orbitals = &self.casscf.orbitals;
        let Lists { aos, aux, .. } = self.lists(members);
        let (ao_shells, _) = shells_covering(&aos, &function_shells(&orbitals.basis));
        let (aux_shells, _) = shells_covering(&aux, &function_shells(&orbitals.aux));
        let blocks = aux_shells
            .par_iter()
            .map(|&k| (k, self.integrals.block(k, &ao_shells, &ao_shells)))
            .collect();
        Regions {
            held: Held { aos, blocks },
            ..self.clone()
        }
    }

    fn lists(&self, members: &[usize]) -> Lists {
        let maps = &self.domains;
        let active = self.casscf.orbitals.n_lmo()..maps.lmo_pao.n_rows();
        let occupied: Vec<usize> = members.iter().copied().chain(active).collect();
        let paos = maps.lmo_pao.row_union(&occupied);
        let mut aos = [
            maps.lmo_ao.row_union(&occupied),
            maps.pao_ao.row_union(&paos),
        ]
        .concat();
        aos.sort_unstable();
        aos.dedup();
        Lists {
            aux: maps.lmo_aux.row_union(&occupied),
            occupied,
            paos,
            aos,
        }
    }

    /// The region of the LMOs `members`, sorted; none is the active space
    /// alone.
    ///
    /// Its PAO and its fitting domain are the unions of the members' and of
    /// every active orbital's own, so any two members' pair domain is within
    /// them.
    ///
    /// # Errors
    ///
    /// An eigendecomposition not converging, or a metric block that is not
    /// positive definite.
    #[debug_requires(members.is_sorted_by(|a, b| a < b), "the members are sorted, each once")]
    #[debug_requires(
        members.iter().all(|&i| i < self.casscf.orbitals.n_lmo()),
        "every member is an LMO"
    )]
    #[debug_requires(
        !members.is_empty() || !self.casscf.active.is_empty(),
        "the region has an occupied orbital"
    )]
    pub fn region(&self, members: &[usize]) -> Result<Region> {
        let orbitals = &self.casscf.orbitals;
        let nao = orbitals.nao();
        let Lists {
            occupied,
            paos,
            aos,
            aux,
        } = self.lists(members);

        let mut atoms: Vec<usize> = paos.iter().map(|&p| orbitals.paos.atoms[p]).collect();
        atoms.dedup();
        let domain = orbitals.paos.domain(&atoms, self.s_cut)?;
        let nv = domain.len();
        let mut coefficients = Vec::with_capacity(nao * (occupied.len() + nv));
        for &i in members {
            coefficients.extend_from_slice(&orbitals.lmos.coefficients[nao * i..][..nao]);
        }
        coefficients.extend_from_slice(&self.casscf.active);
        let mut pao_columns = Vec::with_capacity(nao * paos.len());
        for &p in &paos {
            pao_columns.extend_from_slice(&orbitals.paos.coefficients[nao * p..][..nao]);
        }
        coefficients.extend(matmul(
            &pao_columns,
            (nao, paos.len()),
            false,
            &domain.transform,
            (paos.len(), nv),
            false,
        ));
        let n = coefficients.len() / nao;
        let b = self.fitted(&coefficients, &aos, &aux)?;

        let half = matmul(
            &self.casscf.fock,
            (nao, nao),
            false,
            &coefficients,
            (nao, n),
            false,
        );
        let fock = matmul(&coefficients, (nao, n), true, &half, (nao, n), false);
        let nc = members.len();
        let mut closed = vec![0.0; nc * nc];
        closed.iter_mut().step_by(nc + 1).for_each(|x| *x = 2.0);
        let of_members = field(&b, n, 0..nc, &closed);
        let f_active = field(&b, n, nc..occupied.len(), &self.casscf.gamma);
        let mut h = fock.clone();
        add(&mut h, -1.0, &of_members);
        add(&mut h, -1.0, &f_active);
        Ok(Region {
            members: members.to_vec(),
            n_active: occupied.len() - nc,
            virtuals: Virtuals::new(&orbitals.paos, paos, domain.transform),
            aos,
            aux,
            coefficients,
            fock,
            h,
            f_active,
            b,
        })
    }

    /// `(K|μν)` of the functions K of aux shell `k` over `aos`, the functions
    /// of `ao_shells`: from the integrals held if they have them.
    fn block(&self, k: usize, aos: &[usize], ao_shells: &[usize]) -> Cow<'_, [f64]> {
        let held = &self.held;
        let kept = held.blocks.get(&k);
        if let Some(block) = kept.filter(|_| held.aos == aos) {
            return Cow::Borrowed(block);
        }
        let place = |mu| held.aos.binary_search(mu).ok();
        let places: Option<Vec<usize>> = aos.iter().map(place).collect();
        let (Some(block), Some(places)) = (kept, places) else {
            return Cow::Owned(self.integrals.block(k, ao_shells, ao_shells));
        };
        let m = held.aos.len();
        let mut out = Vec::with_capacity(aos.len().pow(2) * block.len() / m.pow(2));
        for ao in block.chunks_exact(m * m) {
            for nu in &places {
                out.extend(places.iter().map(|mu| ao[mu + m * nu]));
            }
        }
        Cow::Owned(out)
    }

    /// `B` over the columns of `c`, each summed over `aos` alone, fitted in
    /// `aux`. Both lists are closed under atoms.
    fn fitted(&self, c: &[f64], aos: &[usize], aux: &[usize]) -> Result<Vec<f64>> {
        let orbitals = &self.casscf.orbitals;
        let nao = orbitals.nao();
        let (m, n, nk) = (aos.len(), c.len() / nao, aux.len());
        let l = cholesky(&metric_block(&orbitals.metric, aux), nk)
            .map_err(|e| e.with_context("a region's fitting domain"))?;
        let rows: Vec<f64> = c
            .chunks_exact(nao)
            .flat_map(|column| aos.iter().map(|&mu| column[mu]))
            .collect();
        let (ao_shells, _) = shells_covering(aos, &function_shells(&orbitals.basis));
        let (aux_shells, _) = shells_covering(aux, &function_shells(&orbitals.aux));

        // (p q|K), q ≤ p, each K's packed.
        let packed: Vec<Vec<f64>> = aux_shells
            .par_iter()
            .map(|&k| {
                let block = self.block(k, aos, &ao_shells);
                let mut out = Vec::new();
                for ao in block.chunks_exact(m * m) {
                    let half = matmul(ao, (m, m), false, &rows, (m, n), false);
                    let full = matmul(&rows, (m, n), true, &half, (m, n), false);
                    for p in 0..n {
                        out.extend((0..=p).map(|q| full[p + n * q]));
                    }
                }
                out
            })
            .collect();
        let mut fitted = transposed(&packed.concat(), (lower_index(n, 0), nk));
        drop(packed);
        fitted
            .par_chunks_mut(nk * COLUMNS)
            .for_each(|columns| solve_lower(&l, nk, false, columns));
        let mut b = Vec::with_capacity(nk * n * n);
        for q in 0..n {
            for p in 0..n {
                b.extend_from_slice(&fitted[nk * lower_index(p.max(q), p.min(q))..][..nk]);
            }
        }
        Ok(b)
    }
}

impl Region {
    /// The orbitals: the members, the active and the virtual ones.
    #[must_use]
    pub fn n(&self) -> usize {
        self.members.len() + self.n_active + self.virtuals.len()
    }

    /// The fitting functions.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.aux.len()
    }

    /// Where a space's orbitals are among all.
    #[must_use]
    pub fn range(&self, space: Space) -> Range<usize> {
        let nc = self.members.len();
        match space {
            Space::Core => 0..nc,
            Space::Active => nc..nc + self.n_active,
            Space::Virtual => nc + self.n_active..self.n(),
        }
    }

    /// `B^K_pq` with p and q of the two spaces, K fastest and then p.
    #[must_use]
    pub fn block(&self, [p, q]: [Space; 2]) -> Vec<f64> {
        let (nk, n) = (self.naux(), self.n());
        let (p, q) = (self.range(p), self.range(q));
        let mut out = Vec::with_capacity(nk * p.len() * q.len());
        for q in q {
            out.extend_from_slice(&self.b[nk * (p.start + n * q)..nk * (p.end + n * q)]);
        }
        out
    }

    /// `(pq|rs) = Σ_K B^K_pq B^K_rs` with the four of these spaces, p
    /// fastest, made here at every call. One with four virtual labels is
    /// `n_v⁴` numbers.
    #[must_use]
    pub fn g(&self, [p, q, r, s]: [Space; 4]) -> Vec<f64> {
        let nk = self.naux();
        let (left, right) = (self.block([p, q]), self.block([r, s]));
        let (npq, nrs) = (left.len() / nk, right.len() / nk);
        let mut out = vec![0.0; npq * nrs];
        if out.is_empty() {
            return out;
        }
        out.par_chunks_mut(npq * COLUMNS)
            .zip(right.par_chunks(nk * COLUMNS))
            .for_each(|(out, right)| {
                let d = (nk, right.len() / nk);
                out.copy_from_slice(&matmul(&left, (nk, npq), true, right, d, false));
            });
        out
    }

    /// `Tᵀ S̃ Q`, n_v × `space.len()`, T this region's virtual orbitals and Q
    /// `space`'s: it takes amplitudes into the region. `paos` are the
    /// reference's.
    #[must_use]
    pub fn carry_in(&self, space: &Virtuals, paos: &Paos) -> Vec<f64> {
        self.virtuals.overlap(space, paos)
    }

    /// `Qᵀ S̃ T`, `space.len()` × n_v, the transpose of [`Region::carry_in`]: it
    /// takes residuals out.
    #[must_use]
    pub fn carry_out(&self, space: &Virtuals, paos: &Paos) -> Vec<f64> {
        space.overlap(&self.virtuals, paos)
    }
}

/// `Σ_oo' d_oo' [(pq|oo') − ½ (po|o'q)]` over the `n` orbitals of `b`, the
/// occupied ones `of` with the symmetric density `d`: `n × n`.
fn field(b: &[f64], n: usize, of: Range<usize>, d: &[f64]) -> Vec<f64> {
    let nk = b.len() / (n * n);
    let no = of.len();
    let slab = nk * n;
    let columns = &b[slab * of.start..slab * of.end];
    let mut fitted = vec![0.0; nk];
    for (o, column) in columns.chunks_exact(slab).enumerate() {
        for (x, row) in column[nk * of.start..]
            .chunks_exact(nk)
            .take(no)
            .enumerate()
        {
            add(&mut fitted, d[x + no * o], row);
        }
    }
    let mut out = matmul(b, (nk, n * n), true, &fitted, (nk, 1), false);
    let dressed = matmul(columns, (slab, no), false, d, (no, no), false);
    let exchange: Vec<Vec<f64>> = columns
        .par_chunks(slab)
        .zip(dressed.par_chunks(slab))
        .map(|(x, y)| matmul(x, (nk, n), true, y, (nk, n), false))
        .collect();
    for k in &exchange {
        add(&mut out, -0.5, k);
    }
    out
}
