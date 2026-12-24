//! The closed-shell and the active part together, in the natural orbitals
//! (#6325).
//!
//! The residual at given amplitudes and CI vector c is
//!
//! 1. **the closed-shell part**, [`Equations::residual`] over every pair of
//!    the molecule;
//! 2. **the active part** ([`Active`]): the amplitudes whose LMOs are all in
//!    the region, carried from their own orbitals into the region's, the
//!    plan's `active` block, and the result carried back, so cut to each
//!    key's space. No other LMO has an amplitude with an active label;
//! 3. for `Sir`, **what the region does not see of the singles' residual**
//!    ([`Residual::singles_beyond`]).
//!
//! ```text
//! let residual = Residual::new(&plan, &casscf, &equations, &spaces, Some(&region))?;
//! let point = residual.point(&ci)?;       // once a CI vector
//! let gathered = residual.gather(&t);     // once a set of amplitudes
//! let r = residual.at(&point, &gathered)?;
//! ```
//!
//! [`Gathered`] is also what the energy takes: `closed` is
//! [`Equations::energy`]'s, `region` `crate::effective`'s. Arrays are
//! column-major, residuals in hartree. `notes/residual.md` is the account.

use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::{Amplitudes as ClosedShell, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use rayon::prelude::*;

use crate::basis::{Basis, Family, Key, normal_order_shift};
use crate::execute::{Amplitudes as Whole, Fixed, Integrals, Operators, Program, Sizes};
use crate::plan::{Class, Plan, Space};
use crate::reference::Casscf;
use crate::region::Region;
use crate::spaces::{Spaces, carried};

/// The most bytes [`Residual`]'s whole program may keep of a CI vector, the
/// integrals of four virtual labels among them; a run holds some five times
/// that. A larger region is run under [`CAP`].
pub const WHOLE: usize = 1_000_000_000;

/// The most bytes of a program that keeps none of those integrals, which is
/// given no more of them than it needs.
pub const CAP: usize = 8_000_000_000;

/// Every amplitude, or every residual, each in its own space.
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// The closed-shell part's, as `fb_dlpno_ccsd` has them: the singles of
    /// the LMOs outside the region, empty for one in it, and every pair's
    /// doubles. A weak pair's residual is empty.
    pub closed: ClosedShell,
    /// One a part of [`Spaces::parts`], the raw arrays of its key
    /// ([`Key`]). An LMO of the region has its singles here, the first array
    /// of its `Sir`.
    pub active: Vec<Vec<Vec<f64>>>,
}

/// One set of amplitudes as each part of the equations takes it.
#[derive(Clone, Debug)]
pub struct Gathered {
    /// The whole molecule's singles and doubles.
    pub closed: ClosedShell,
    /// The raw amplitudes of every class over the region, the weak pairs'
    /// doubles in them; no class without a region.
    pub region: Whole,
}

/// What of the residual depends on the CI vector.
#[derive(Clone, Debug)]
pub struct Point {
    fixed: Option<Fixed>,
    /// `normal_order_shift` of `Sir`, `[k, t, u]`.
    shift: Vec<f64>,
}

/// What evaluations of the residual took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    /// The closed-shell part's wall time.
    pub closed: Duration,
    /// All the rest's: the active part and the region's own singles.
    pub active: Duration,
    /// The most bytes the active part's program held.
    pub peak: usize,
}

impl Spent {
    /// This and `more`, one after the other.
    #[must_use]
    pub fn and(self, more: Spent) -> Spent {
        Spent {
            closed: self.closed + more.closed,
            active: self.active + more.active,
            peak: self.peak.max(more.peak),
        }
    }
}

/// The residual of one molecule in one set of spaces: all that no amplitude
/// and no CI vector is in.
#[derive(Debug)]
pub struct Residual<'a> {
    equations: &'a Equations,
    spaces: &'a Spaces,
    casscf: &'a Casscf,
    active: Option<Active<'a>>,
    /// The kept pairs within the region, the first of [`Active`]'s keys; the
    /// others are `spaces`' parts.
    pairs: Vec<usize>,
}

impl<'a> Residual<'a> {
    /// The residual over `equations`, which are [`Spaces::equations`] of
    /// `spaces`, and `region`, [`crate::first_order::FirstOrder::region`]'s.
    /// Without active orbitals there is no region, and the closed-shell part
    /// is all.
    ///
    /// # Errors
    ///
    /// The region is too large for a program under [`CAP`].
    #[debug_requires(
        region.is_some() || spaces.parts.is_empty(),
        "the active classes have a region"
    )]
    pub fn new(
        plan: &Plan,
        casscf: &'a Casscf,
        equations: &'a Equations,
        spaces: &'a Spaces,
        region: Option<&'a Region>,
    ) -> Result<Residual<'a>> {
        let bases = &equations.bases;
        let mut pairs = Vec::new();
        let mut active = None;
        if let Some(region) = region {
            let inside = |i: &usize| region.members.binary_search(i).is_ok();
            pairs = (0..bases.pairs.len())
                .filter(|&p| bases.pairs[p].iter().all(inside))
                .collect();
            let of_pairs = pairs.iter().map(|&p| {
                let [i, j] = &bases.pairs[p];
                let lmos = if i == j { 1 } else { 2 };
                (Family::Sijrs, &bases.pairs[p][..lmos], &bases.pair[p])
            });
            let parts = spaces.parts.iter();
            let parts = parts.map(|x| (x.key.family(), &x.lmos[..], &x.virtuals));
            let keys: Vec<_> = of_pairs.chain(parts).collect();
            active = Some(Active::new(plan, casscf, region, &keys, WHOLE)?);
        }
        Ok(Residual {
            equations,
            spaces,
            casscf,
            active,
            pairs,
        })
    }

    /// The part in V(i) of the region's whole `[i, a]`, for each `Sir` of the
    /// parts.
    fn singles_of(&self, whole: &[f64]) -> Vec<Vec<f64>> {
        let keys = self.active.iter().flat_map(|x| &x.keys);
        keys.filter(|key| key.family == Family::Sir)
            .map(|key| key.taken(Class::Ia, whole))
            .collect()
    }

    /// What `ci` brings, over the reference's determinants and normalised.
    /// F⁰ and with it the closed-shell part and the region's matrices stay
    /// those of the reference.
    ///
    /// # Errors
    ///
    /// None at a vector over the determinants.
    pub fn point(&self, ci: &[f64]) -> Result<Point> {
        let Some(active) = &self.active else {
            return Ok(Point {
                fixed: None,
                shift: Vec::new(),
            });
        };
        let gamma = self.casscf.space.rdms(ci);
        let shift = normal_order_shift(Class::Sir, &gamma[0], self.casscf.space.n_orb());
        Ok(Point {
            fixed: Some(active.fix(&gamma)?),
            shift: shift.expect("Sir has a partner single"),
        })
    }

    /// `t` for each part of the equations.
    #[debug_requires(eq!(t.active.len(), self.spaces.parts.len()), "each part has its arrays")]
    #[must_use]
    pub fn gather(&self, t: &Amplitudes) -> Gathered {
        let mut closed = t.closed.clone();
        for (part, arrays) in self.spaces.parts.iter().zip(&t.active) {
            if part.key.family() == Family::Sir {
                closed.t1[part.lmos[0]].clone_from(&arrays[0]);
            }
        }
        let region = self.active.as_ref().map(|active| {
            // t_Sijrs[i, j, r, s] is half of t_ij^rs.
            let doubles = self.pairs.iter().map(|&p| {
                let half: Vec<f64> = closed.t2[p].iter().map(|x| 0.5 * x).collect();
                let [i, j] = self.equations.bases.pairs[p];
                if i == j {
                    return vec![half];
                }
                let n = half.len().isqrt();
                vec![[&half[..], &transposed(&half, (n, n))].concat()]
            });
            let every: Vec<_> = doubles.chain(t.active.iter().cloned()).collect();
            active.gather(&every)
        });
        Gathered {
            region: region.unwrap_or_default(),
            closed,
        }
    }

    /// The residual at `t`: raw for the active parts, the whole of `ia` with
    /// its LMO's `Sir`; for the singles outside the region and the doubles in
    /// `fb_dlpno_ccsd`'s form, which [`Equations::updated`] takes.
    ///
    /// # Errors
    ///
    /// A class of the region's amplitudes is missing or not of its size.
    pub fn at(&self, point: &Point, t: &Gathered) -> Result<Amplitudes> {
        Ok(self.timed(point, t)?.0)
    }

    /// [`Residual::at`], and what it took.
    ///
    /// # Errors
    ///
    /// [`Residual::at`]'s.
    pub fn timed(&self, point: &Point, t: &Gathered) -> Result<(Amplitudes, Spent)> {
        let start = Instant::now();
        let mut closed = self.equations.residual(&t.closed);
        let mut spent = Spent {
            closed: start.elapsed(),
            ..Spent::default()
        };
        let (Some(active), Some(fixed)) = (&self.active, &point.fixed) else {
            let active = Vec::new();
            return Ok((Amplitudes { closed, active }, spent));
        };
        let start = Instant::now();
        let beyond = self.singles_beyond(t, &closed)?;
        let (mut parts, peak) = active.with_peak(fixed, &t.region)?;
        let mut own = parts.split_off(self.pairs.len());
        for (&p, raw) in self.pairs.iter().zip(&parts) {
            // The raw one is 4 R − 2 Rᵀ. The array's second half is (j, i)'s.
            let r = &mut closed.t2[p];
            let n = r.len().isqrt();
            let raw = &raw[0][..r.len()];
            add(r, 1.0 / 3.0, raw);
            add(r, 1.0 / 6.0, &transposed(raw, (n, n)));
        }
        let singles = self.spaces.parts.iter().zip(&mut own);
        let singles = singles.filter(|(part, _)| part.key.family() == Family::Sir);
        for ((part, r), beyond) in singles.zip(&beyond) {
            let r1 = std::mem::take(&mut closed.t1[part.lmos[0]]);
            add(&mut r[0], 2.0, &r1);
            for (r, g) in r[1].chunks_exact_mut(beyond.len().max(1)).zip(&point.shift) {
                add(r, -g, beyond);
            }
        }
        spent.active = start.elapsed();
        spent.peak = peak.max(fixed.peak());
        let made = Amplitudes {
            closed,
            active: own,
        };
        Ok((made, spent))
    }

    /// The bytes held for the active part from one iteration to the next,
    /// beside the region: the overlaps of the keys' orbitals with the region's,
    /// and the program's fixed nodes at one CI vector.
    #[must_use]
    pub fn stored(&self) -> [usize; 2] {
        let Some(active) = &self.active else {
            return [0; 2];
        };
        let keys = active.keys.iter();
        let overlaps: usize = keys.map(|x| x.carry_in.len() + x.carry_out.len()).sum();
        let fixed = active.program.fixed_elements() + active.singles.fixed_elements();
        [overlaps, fixed].map(|x| size_of::<f64>() * x)
    }

    /// `ΔR_ia`, raw, for each `Sir` of the parts, in their order and in V(i):
    /// the closed-shell singles' residual over the whole molecule, `closed`'s,
    /// less the region's own over its own integrals. It is the coupling to
    /// what is outside the region, and with none outside what the closed-shell
    /// part cuts: its fitting domains, and `t_i` in the pairs' orbitals.
    ///
    /// # Errors
    ///
    /// As [`Residual::at`].
    pub fn singles_beyond(&self, t: &Gathered, closed: &ClosedShell) -> Result<Vec<Vec<f64>>> {
        let Some(active) = &self.active else {
            return Ok(Vec::new());
        };
        let mut out = self.singles_of(&active.closed_singles(&t.region)?);
        let parts = self.spaces.parts.iter();
        let singles = parts.filter(|x| x.key.family() == Family::Sir);
        for (part, out) in singles.zip(&mut out) {
            for (x, r1) in out.iter_mut().zip(&closed.t1[part.lmos[0]]) {
                *x = 2.0 * r1 - *x;
            }
        }
        Ok(out)
    }

    /// `Xᵀ r` of every active part, `basis` the one at the CI vector `r` was
    /// made at.
    #[debug_requires(eq!(r.active.len(), self.spaces.parts.len()), "each part has its arrays")]
    #[must_use]
    pub fn orthogonal(&self, basis: &Basis, r: &Amplitudes) -> Vec<Vec<f64>> {
        let parts = self.spaces.parts.par_iter().zip(&r.active);
        parts
            .map(|(part, r)| basis.to_orthogonal(&part.key, r))
            .collect()
    }
}

/// The active part on one region, for keys in orbitals of their own: every
/// term with an active label, and `ia`'s in F⁰'s block between LMOs and virtual
/// orbitals, which `fb_dlpno_ccsd` takes as zero.
///
/// Two amplitudes never share a virtual label, so each one of an integral
/// meets an amplitude or the projection and takes that one's space. The
/// residual over the region's orbitals, cut to a key's, is then the one that
/// is made in the keys' spaces throughout.
#[derive(Debug)]
pub struct Active<'a> {
    region: &'a Region,
    sizes: Sizes,
    keys: Vec<Held>,
    program: Program,
    singles: Program,
    singles_fixed: Fixed,
    /// `B^K_kc`, the region's LMOs and virtual orbitals.
    b_ov: Vec<f64>,
    /// `F⁰_kc`, zero but for the CASSCF's convergence.
    f_ov: Vec<f64>,
}

/// One key's place in the region.
#[derive(Clone, Debug)]
struct Held {
    family: Family,
    /// The key's orbitals, and the region's.
    dims: (usize, usize),
    /// Those by these, and back.
    carry_in: Vec<f64>,
    carry_out: Vec<f64>,
    /// [`Key::places`] of each class.
    places: Vec<Vec<usize>>,
}

impl Held {
    /// The key's part of the whole array of `class`, in its own orbitals.
    fn taken(&self, class: Class, whole: &[f64]) -> Vec<f64> {
        let at = self.family.classes().iter().position(|&x| x == class);
        let places = &self.places[at.expect("a class of the family")];
        let part: Vec<f64> = places.iter().map(|&at| whole[at]).collect();
        let labels = self.family.virtuals();
        carried(labels, &self.carry_out, self.dims.1, &part)
    }
}

impl<'a> Active<'a> {
    /// The active part of `region`, which is `casscf`'s, for `keys`: a
    /// family, its LMOs, all in the region, as [`crate::first_order::Part`]
    /// has them, and its orbitals. The program is [`program`]'s.
    ///
    /// # Errors
    ///
    /// As [`Residual::new`].
    #[debug_requires(
        eq!(region.n_active, casscf.space.n_orb()),
        "the region has the reference's active orbitals"
    )]
    pub fn new(
        plan: &Plan,
        casscf: &Casscf,
        region: &'a Region,
        keys: &[(Family, &[usize], &Virtuals)],
        whole: usize,
    ) -> Result<Active<'a>> {
        let sizes = Sizes {
            core: region.members.len(),
            active: region.n_active,
            virtuals: region.virtuals.len(),
        };
        let paos = &casscf.orbitals.paos;
        let held = |&(family, lmos, virtuals): &(Family, &[usize], &Virtuals)| {
            let position = |k: usize| {
                let i = &lmos[k % lmos.len()];
                region.members.binary_search(i).expect("a member")
            };
            let core: Vec<usize> = (0..family.cores()).map(position).collect();
            let carry_in = if family.virtuals() > 0 {
                region.carry_in(virtuals, paos)
            } else {
                Vec::new()
            };
            let dims = (virtuals.len(), sizes.virtuals);
            let places = |&class: &Class| Key::places(class, &core, sizes);
            Held {
                family,
                dims,
                carry_out: transposed(&carry_in, (dims.1, carry_in.len() / dims.1.max(1))),
                carry_in,
                places: family.classes().iter().map(places).collect(),
            }
        };
        let electrons = casscf.space.n_elec();
        let singles = Program::new(&plan.region_singles, sizes, electrons);
        // The closed-shell part's own one-electron matrix over the region,
        // F⁰ without an element between an LMO and a virtual orbital.
        let n = region.n();
        let mut h = region.h.clone();
        add(&mut h, 1.0, &region.f_active);
        for a in region.range(Space::Virtual) {
            for i in region.range(Space::Core) {
                h[i + n * a] -= region.fock[i + n * a];
                h[a + n * i] -= region.fock[a + n * i];
            }
        }
        let singles_fixed = singles.fix(&Operators {
            h: &h,
            f_active: &[],
            g: &integrals(region),
            gamma: &[],
        })?;
        let program = program(plan, sizes, electrons, region.naux(), whole)?;
        Ok(Active {
            region,
            sizes,
            keys: keys.par_iter().map(held).collect(),
            program,
            singles,
            singles_fixed,
            b_ov: region.block([Space::Core, Space::Virtual]),
            f_ov: region
                .range(Space::Virtual)
                .flat_map(|a| &region.fock[n * a..][..sizes.core])
                .copied()
                .collect(),
        })
    }

    /// All that has no amplitude in it, `gamma` the density matrices of a CI
    /// vector.
    ///
    /// # Errors
    ///
    /// None at density matrices over the active orbitals.
    pub fn fix(&self, gamma: &[Vec<f64>]) -> Result<Fixed> {
        self.program.fix(&Operators {
            h: &self.region.h,
            f_active: &self.region.f_active,
            g: &integrals(self.region),
            gamma,
        })
    }

    /// The raw amplitudes `t`, the arrays of each key, over the region. A key
    /// that is not given is zero.
    #[debug_requires(eq!(t.len(), self.keys.len()), "each key has its arrays")]
    #[must_use]
    pub fn gather(&self, t: &[Vec<Vec<f64>>]) -> Whole {
        let mut out: Whole = Class::ALL
            .map(|class| (class, vec![0.0; self.sizes.elements(class)]))
            .into();
        let into = |(key, arrays): (&Held, &Vec<Vec<f64>>)| -> Vec<Vec<f64>> {
            let labels = key.family.virtuals();
            let arrays = arrays.iter();
            arrays
                .map(|x| carried(labels, &key.carry_in, key.dims.0, x))
                .collect()
        };
        let arrays: Vec<_> = self.keys.par_iter().zip(t).map(into).collect();
        for (key, arrays) in self.keys.iter().zip(arrays) {
            let classes = key.family.classes().iter();
            for ((class, places), array) in classes.zip(&key.places).zip(arrays) {
                let whole = out.get_mut(class).expect("every class");
                for (&at, x) in places.iter().zip(array) {
                    whole[at] = x;
                }
            }
        }
        out
    }

    /// The raw active part at the region's amplitudes, for each key in its
    /// own orbitals.
    ///
    /// # Errors
    ///
    /// As [`Residual::at`].
    pub fn at(&self, fixed: &Fixed, region: &Whole) -> Result<Vec<Vec<Vec<f64>>>> {
        Ok(self.with_peak(fixed, region)?.0)
    }

    /// [`Active::at`], and the most bytes the program held.
    fn with_peak(&self, fixed: &Fixed, region: &Whole) -> Result<(Vec<Vec<Vec<f64>>>, usize)> {
        let (mut whole, timings) = self.program.timed(fixed, region)?;
        // 2 F_ia + 2 Σ_kc (2 t_ik^ac − t_ik^ca) F_kc − 2 Σ_kc t_ic F_kc t_ka.
        let (nc, nv) = (self.sizes.core, self.sizes.virtuals);
        let singles = whole.get_mut(Class::Ia.name()).expect("every class");
        add(singles, 2.0, &self.f_ov);
        for (at, t) in region[&Class::Sijrs].iter().enumerate() {
            let (i, k) = (at % nc, at / nc % nc);
            let (a, c) = (at / (nc * nc) % nv, at / (nc * nc * nv));
            singles[i + nc * a] += 8.0 * t * self.f_ov[k + nc * c];
            singles[i + nc * c] -= 4.0 * t * self.f_ov[k + nc * a];
        }
        add(
            singles,
            -2.0,
            &self.through_holes(&region[&Class::Ia], &self.f_ov),
        );
        let of_key = |key: &Held| {
            let classes = key.family.classes().iter();
            classes
                .map(|&class| key.taken(class, &whole[class.name()]))
                .collect()
        };
        Ok((self.keys.par_iter().map(of_key).collect(), timings.peak))
    }

    /// The region's own closed-shell residual of `ia`, raw, `[i, a]` over the
    /// region: the terms that `fb_dlpno_ccsd`'s singles have when there is no
    /// other LMO. The plan's stop at the second commutator; the one term of
    /// the third is added.
    fn closed_singles(&self, region: &Whole) -> Result<Vec<f64>> {
        let mut made = self.singles.evaluate(&self.singles_fixed, region)?;
        let mut out = made.remove(Class::Ia.name()).expect("its one array");
        let (nc, nv) = (self.sizes.core, self.sizes.virtuals);
        let nk = self.region.naux();
        let (t, b) = (&region[&Class::Ia], &self.b_ov);
        // F_kc = Σ_ld [2 (kc|ld) − (kd|lc)] t_ld.
        let ov = nc * nv;
        let x = matmul(b, (nk, ov), false, t, (ov, 1), false);
        let mut f = matmul(b, (nk, ov), true, &x, (nk, 1), false);
        f.iter_mut().for_each(|x| *x *= 2.0);
        // [K, k, l], and then [K, l, k].
        let m = matmul(b, (nk * nc, nv), false, t, (nc, nv), true);
        let column = |at: usize| &m[nk * at..][..nk];
        let turned: Vec<f64> = (0..nc * nc)
            .flat_map(|at| column(at / nc + nc * (at % nc)))
            .copied()
            .collect();
        let dims = (nk * nc, nc);
        add(
            &mut f,
            -1.0,
            &matmul(&turned, dims, true, b, (nk * nc, nv), false),
        );
        add(&mut out, -2.0, &self.through_holes(t, &f));
        Ok(out)
    }

    /// `Σ_kc t_ic f_kc t_ka`.
    fn through_holes(&self, t: &[f64], f: &[f64]) -> Vec<f64> {
        let (nc, nv) = (self.sizes.core, self.sizes.virtuals);
        let tf = matmul(t, (nc, nv), false, f, (nc, nv), true);
        matmul(&tf, (nc, nc), false, t, (nc, nv), false)
    }
}

/// The active part's program for a region of `sizes` with `naux` fitting
/// functions and `electrons` active electrons: the whole one if that keeps at
/// most `whole` bytes, and else one under [`CAP`].
///
/// # Errors
///
/// `CAP` does not suffice.
pub fn program(
    plan: &Plan,
    sizes: Sizes,
    electrons: usize,
    naux: usize,
    whole: usize,
) -> Result<Program> {
    let program = Program::new(&plan.active, sizes, electrons);
    if size_of::<f64>() * program.fixed_elements() <= whole {
        return Ok(program);
    }
    let under = |bytes| Program::capped(&plan.active, sizes, electrons, naux, bytes);
    // In more than its need a run only holds what it is done with.
    under(under(CAP)?.room().bytes)
}

/// `(pq|rs)` over the region, from its B: a program makes what it reads.
fn integrals(region: &Region) -> Integrals {
    Integrals::fitted(region.naux(), |spaces| region.block(spaces))
}
