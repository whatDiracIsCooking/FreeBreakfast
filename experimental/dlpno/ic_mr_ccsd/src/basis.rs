//! The metric, its cut, and the maps to and from orthogonal amplitudes
//! (#6318): `experimental/ic_mr_ccsd/note/design.md`, "The metric and its
//! cut".
//!
//! `S_ρσ = ⟨0|τ_ρ† τ_σ|0⟩` depends on the external labels only through
//! `i = j` and `r = s`, so [`Metric`] makes it once a CI vector over two core
//! and two virtual orbitals, and [`Basis`] holds one small block a
//! [`Family`] and coincidence pattern. The maps then take the arrays of one
//! [`Key`], whose virtual labels run over any number of orthonormal orbitals.
//!
//! ```text
//! let metric = Metric::new(&plan, &space);          // once
//! let basis = metric.basis(&ci, &fock, eta)?;       // once a CI vector
//! let key = Key::new(Family::Sir, &[i], v.len());   // V(i)'s orbitals
//! let r = basis.to_orthogonal(&key, &[r_ia, r_sir]);
//! let d = basis.denominators(&key, &[f_ii], &f_rr);
//! let t = basis.to_raw(&key, &t);                  // t[0] of ia, t[1] of Sir
//! ```
//!
//! `notes/basis.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};

use crate::active::ActiveSpace;
use crate::execute::{Amplitudes, Arrays, Integrals, Operators, Program, Sizes};
use crate::plan::{Class, Plan, Space};

/// The core and the virtual orbitals that show every coincidence.
const EXTERNAL: usize = 2;

/// The operators that one kept function is made of: a double alone, or a
/// double and its partner single, which have the same external labels and
/// overlap. It is named by its double.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[allow(missing_docs, reason = "the names are the method's")]
pub enum Family {
    /// `ia` and `Sir`.
    Sir,
    /// `it` and `Si`.
    Si,
    /// `at` and `Sr`.
    Sr,
    Sijrs,
    Sijr,
    Srsi,
    Srs,
    Sij,
}

impl Family {
    /// Every family.
    pub const ALL: [Self; 8] = [
        Self::Sir,
        Self::Si,
        Self::Sr,
        Self::Sijrs,
        Self::Sijr,
        Self::Srsi,
        Self::Srs,
        Self::Sij,
    ];

    /// Its classes, the partner single first.
    #[must_use]
    pub fn classes(self) -> &'static [Class] {
        match self {
            Self::Sir => &[Class::Ia, Class::Sir],
            Self::Si => &[Class::It, Class::Si],
            Self::Sr => &[Class::At, Class::Sr],
            Self::Sijrs => &[Class::Sijrs],
            Self::Sijr => &[Class::Sijr],
            Self::Srsi => &[Class::Srsi],
            Self::Srs => &[Class::Srs],
            Self::Sij => &[Class::Sij],
        }
    }

    /// The core labels of each of its operators, 0 to 2.
    #[must_use]
    pub fn cores(self) -> usize {
        self.labels(Space::Core)
    }

    /// The virtual labels of each of its operators, 0 to 2.
    #[must_use]
    pub fn virtuals(self) -> usize {
        self.labels(Space::Virtual)
    }

    fn labels(self, space: Space) -> usize {
        let axes = self.classes()[0].axes();
        axes.into_iter().filter(|&x| x == Some(space)).count()
    }
}

/// One family at one LMO, one pair of them or none, over the virtual
/// orbitals of its own.
///
/// **Its arrays**, one a class of [`Family::classes`], are column-major: the
/// class's axes ([`Class::axes`]) without the core ones, and at `i ≠ j` one
/// more, the slowest, of length 2: the operators of (i, j), then those of
/// (j, i). So `ia` is `[a]`, `Sir` `[r, k, t, u]`, and `Sijr` `[r, t]` at
/// (i, i) and `[r, t, order]` at another pair. `Sijrs`, `Srs` and `Sij` name
/// every operator twice, and amplitudes and residuals have both.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Key {
    family: Family,
    /// (i, j) and (j, i) are two sets of operators.
    two_orders: bool,
    virtuals: usize,
}

impl Key {
    /// Where an array of a key stands in the class's whole one over `sizes`:
    /// the key at the core orbitals `core`, each of `sizes.core`, over all
    /// the virtual ones. `array[k] = whole[places[k]]`.
    #[debug_requires(core.iter().all(|&i| i < sizes.core), "each is a core orbital")]
    #[must_use]
    pub fn places(class: Class, core: &[usize], sizes: Sizes) -> Vec<usize> {
        let mut orders = vec![core.to_vec()];
        if let &[i, j] = core
            && i != j
        {
            orders.push(vec![j, i]);
        }
        let of = |core: Vec<usize>| {
            let mut core = core.into_iter();
            let (mut out, mut stride) = (vec![0], 1);
            for axis in class.axes() {
                let length = axis.map_or(2, |x| sizes.of(x));
                let along = if axis == Some(Space::Core) {
                    let i = core.next().expect("one LMO a core label");
                    i..i + 1
                } else {
                    0..length
                };
                out = along
                    .flat_map(|x| out.iter().map(move |low| low + x * stride))
                    .collect();
                stride *= length;
            }
            out
        };
        orders.into_iter().flat_map(of).collect()
    }

    /// The operators of `family` at the LMOs `core`, over `virtuals` virtual
    /// orbitals, 0 for a family without a virtual label.
    #[debug_requires(eq!(core.len(), family.cores()), "one LMO a core label")]
    #[debug_requires(virtuals == 0 || family.virtuals() > 0, "it has a virtual label")]
    #[must_use]
    pub fn new(family: Family, core: &[usize], virtuals: usize) -> Self {
        Self {
            family,
            two_orders: core.len() == 2 && core[0] != core[1],
            virtuals,
        }
    }

    /// The family.
    #[must_use]
    pub fn family(&self) -> Family {
        self.family
    }

    /// The virtual orbitals.
    #[must_use]
    pub fn virtuals(&self) -> usize {
        self.virtuals
    }

    /// Its choices of the virtual labels.
    fn externals(&self) -> usize {
        self.virtuals.pow(self.family.virtuals() as u32)
    }

    /// The virtual labels of a pattern's orbits, `r < s` for the two of
    /// `r ≠ s`.
    fn orbits(&self, pattern: Pattern) -> Vec<Vec<usize>> {
        let n = self.virtuals;
        match (self.family.virtuals(), pattern.two_virtuals) {
            (0, _) => vec![Vec::new()],
            (1, _) => (0..n).map(|r| vec![r]).collect(),
            (_, false) => (0..n).map(|r| vec![r, r]).collect(),
            (_, true) => (0..n)
                .flat_map(|s| (0..s).map(move |r| vec![r, s]))
                .collect(),
        }
    }
}

/// Which external labels of a family differ. The sets of operators with the
/// same external labels, but for their order, are its orbits.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Pattern {
    family: Family,
    /// `i ≠ j`.
    two_cores: bool,
    /// `r ≠ s`.
    two_virtuals: bool,
}

impl Pattern {
    fn of(family: Family) -> Vec<Self> {
        let choices = |labels| {
            if labels == 2 {
                &[true, false][..]
            } else {
                &[false]
            }
        };
        let mut out = Vec::new();
        for &two_cores in choices(family.cores()) {
            for &two_virtuals in choices(family.virtuals()) {
                out.push(Self {
                    family,
                    two_cores,
                    two_virtuals,
                });
            }
        }
        out
    }

    /// The orders of an orbit's core labels, and of its virtual ones.
    fn orders(self) -> [&'static [bool]; 2] {
        [self.two_cores, self.two_virtuals]
            .map(|two| if two { &[false, true][..] } else { &[false] })
    }

    /// Where an orbit's operators of `class` stand in an array over the
    /// class's own axes, core orbitals 0 and 1 and virtual ones the same:
    /// the labels `k`, `t`, `u`, `v` fastest, then the order of the virtual
    /// labels, then that of the core ones.
    fn places(self, class: Class, sizes: Sizes) -> Vec<usize> {
        let mut out = Vec::new();
        let [cores, virtuals] = self.orders();
        for &core in cores {
            for &virt in virtuals {
                // The labels are (0, 1), (1, 0) or (0, 0).
                let label =
                    |two: bool, turned: bool, at: usize| usize::from(two && (at == 1) != turned);
                let (mut c, mut v, mut stride) = (0, 0, 1);
                let mut places = vec![0];
                for axis in class.axes() {
                    let length = axis.map_or(2, |x| sizes.of(x));
                    let fixed = match axis {
                        Some(Space::Core) => {
                            c += 1;
                            Some(label(self.two_cores, core, c - 1))
                        }
                        Some(Space::Virtual) => {
                            v += 1;
                            Some(label(self.two_virtuals, virt, v - 1))
                        }
                        _ => None,
                    };
                    let along = fixed.map_or(0..length, |x| x..x + 1);
                    places = along
                        .flat_map(|x| places.iter().map(move |low| low + x * stride))
                        .collect();
                    stride *= length;
                }
                out.extend(places);
            }
        }
        out
    }
}

/// The number of a class's labels that are not external, `k` and the active
/// ones.
fn inner(class: Class, n_active: usize) -> usize {
    let lengths = class.axes().into_iter().map(|axis| match axis {
        None => 2,
        Some(Space::Active) => n_active,
        Some(_) => 1,
    });
    lengths.product()
}

/// `G`, `n_active^x × n_active^3` or, for `Sir`, `1 × 2 n_active²`, over the
/// labels that are not external: the double normal-ordered to a singlet
/// `|0⟩` is `τ_d + Σ_s τ_s G_sd`, `s` its partner single at the same external
/// labels, for `gamma` = Γ1. `None` for a double without one.
///
/// The plain double's residual therefore holds `−Gᵀ` times the single's:
/// `+γ_tu` and `−½ γ_tu` times that of `ia` for `Sir`'s two operators.
#[debug_requires(eq!(gamma.len(), n_active * n_active), "gamma is over the active orbitals")]
#[must_use]
pub fn normal_order_shift(double: Class, gamma: &[f64], n_active: usize) -> Option<Vec<f64>> {
    let n = n_active;
    if double == Class::Sir {
        return Some(gamma.iter().flat_map(|x| [-x, 0.5 * x]).collect());
    }
    // Sr's t and v are annihilated, Si's t and u created: the exchanged
    // partner of the single's label.
    let last = match double {
        Class::Sr => true,
        Class::Si => false,
        _ => return None,
    };
    let mut out = vec![0.0; n.pow(4)];
    for v in 0..n {
        for u in 0..n {
            for t in 0..n {
                let column = n * (t + n * (u + n * v));
                out[t + column] -= gamma[u + n * v];
                let (w, exchanged) = if last { (v, u + n * t) } else { (u, t + n * v) };
                out[w + column] += 0.5 * gamma[exchanged];
            }
        }
    }
    Some(out)
}

/// The plan's metric at one active space.
#[derive(Debug)]
pub struct Metric {
    space: ActiveSpace,
    program: Program,
}

impl Metric {
    /// The metric of the CI vectors of `space`.
    #[must_use]
    pub fn new(plan: &Plan, space: &ActiveSpace) -> Self {
        Self {
            space: space.clone(),
            program: Program::new(&plan.metric, sizes(space), space.n_elec()),
        }
    }

    /// `S` over two core, the active and two virtual orbitals, by
    /// `"<bra>,<ket>"` as `notes/plan.md` has it: each class with itself, and
    /// each partner single with its double.
    ///
    /// # Errors
    ///
    /// None at a vector over the space's determinants.
    #[debug_requires(eq!(ci.len(), self.space.len()), "ci is over the determinants")]
    pub fn raw(&self, ci: &[f64]) -> Result<Arrays> {
        self.program.evaluate(
            &self.program.fix(&Operators {
                h: &[],
                f_active: &[],
                g: &Integrals::default(),
                gamma: &self.space.rdms(ci),
            })?,
            &Amplitudes::new(),
        )
    }

    /// The orthogonal operators at the singlet `ci`: a function is kept when
    /// its eigenvalue, of the doubles normal-ordered to `ci`, is over 2 `eta`.
    /// `fock` is the active block of the Fock matrix in
    /// [`Basis::denominators`].
    ///
    /// # Errors
    ///
    /// An eigendecomposition does not converge.
    #[debug_requires(eq!(ci.len(), self.space.len()), "ci is over the determinants")]
    #[debug_requires((dot(ci, ci) - 1.0).abs() < 1e-8, "ci is normalised")]
    #[debug_requires(eq!(fock.len(), self.space.n_orb().pow(2)), "fock is over the active orbitals")]
    pub fn basis(&self, ci: &[f64], fock: &[f64], eta: f64) -> Result<Basis> {
        let raw = self.raw(ci)?;
        // |x⟩ = (F − ⟨F⟩)|0⟩. S is quadratic in the vector, so ⟨0|τ† τ|x⟩'s
        // symmetric part is a quarter of S at 0 + x less S at 0 − x. S's
        // constants, which stand for ⟨0|0⟩, are the same at both.
        let n = self.space.n_orb();
        let mut x = vec![0.0; ci.len()];
        for (at, f) in fock.iter().enumerate() {
            add(&mut x, *f, &self.space.excite(at % n, at / n, ci));
        }
        let mean = dot(ci, &x);
        add(&mut x, -mean, ci);
        let moved = |sign: f64| {
            let mut c = ci.to_vec();
            add(&mut c, sign, &x);
            self.raw(&c)
        };
        let mut change = moved(1.0)?;
        for (name, minus) in moved(-1.0)? {
            let plus = change.get_mut(&name).expect("the same arrays");
            add(plus, -1.0, &minus);
            plus.iter_mut().for_each(|x| *x *= 0.25);
        }

        let mut rdms = self.space.rdms(ci);
        let gamma = std::mem::take(&mut rdms[0]);
        let made = Family::ALL
            .into_iter()
            .flat_map(Pattern::of)
            .map(|pattern| {
                let s = joined(pattern, &raw, sizes(&self.space));
                let change = joined(pattern, &change, sizes(&self.space));
                Block::new(pattern, s, &change, &gamma, fock, n, 2.0 * eta)
            });
        Ok(Basis {
            n_active: n,
            blocks: made.collect::<Result<_>>()?,
        })
    }
}

fn sizes(space: &ActiveSpace) -> Sizes {
    Sizes {
        core: EXTERNAL,
        active: space.n_orb(),
        virtuals: EXTERNAL,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One orbit's square block of [`Metric::raw`]'s arrays, the family's classes
/// one after another.
fn joined(pattern: Pattern, raw: &Arrays, sizes: Sizes) -> Vec<f64> {
    let classes = pattern.family.classes();
    let places: Vec<Vec<usize>> = classes
        .iter()
        .map(|&class| pattern.places(class, sizes))
        .collect();
    let size: usize = places.iter().map(Vec::len).sum();
    let mut out = vec![0.0; size * size];
    let mut right = 0;
    for (k, ket) in classes.iter().enumerate() {
        let mut left = 0;
        for (b, bra) in classes[..=k].iter().enumerate() {
            let array = &raw[&format!("{},{}", bra.name(), ket.name())];
            let rows = sizes.elements(*bra);
            for (q, to) in places[k].iter().zip(right..) {
                for (p, from) in places[b].iter().zip(left..) {
                    let value = array[p + rows * q];
                    out[from + size * to] = value;
                    out[to + size * from] = value;
                }
            }
            left += places[b].len();
        }
        right += places[k].len();
    }
    out
}

/// One pattern's metric and its orthogonal functions, the same at every
/// orbit. Rows are an orbit's operators, class after class, each as
/// [`Pattern::places`] orders them.
#[derive(Clone, Debug)]
struct Block {
    pattern: Pattern,
    rows: usize,
    s: Vec<f64>,
    /// `rows × kept`, over the plain operators: the kept singles, then the
    /// kept doubles.
    x: Vec<f64>,
    /// The part of a denominator that has no external label, one a function.
    numbers: Vec<f64>,
    /// Each class's eigenvalues, ascending, and how many of them are kept.
    spectra: Vec<(Vec<f64>, usize)>,
}

impl Block {
    fn new(
        pattern: Pattern,
        s: Vec<f64>,
        change: &[f64],
        gamma: &[f64],
        fock: &[f64],
        n_active: usize,
        cut: f64,
    ) -> Result<Self> {
        let rows = s.len().isqrt();
        let square = (rows, rows);
        let orders: usize = pattern.orders().iter().map(|x| x.len()).product();
        let mut x: Vec<f64> = Vec::new();
        let mut spectra = Vec::new();
        // The rows of the classes before: the partner single's, or none.
        let mut first = 0;
        for &class in pattern.family.classes() {
            let columns = inner(class, n_active) * orders;
            let dims = (rows, columns);
            // The functions the class is cut in, over the plain operators.
            let mut m = vec![0.0; rows * columns];
            (0..columns).for_each(|k| m[first + k + rows * k] = 1.0);
            if let Some(g) = normal_order_shift(class, gamma, n_active).filter(|_| first > 0) {
                for (to, from) in m.chunks_exact_mut(rows).zip(g.chunks_exact(first)) {
                    to[..first].copy_from_slice(from);
                }
            }
            first += columns;
            // Off the kept singles.
            let kept = (rows, x.len() / rows.max(1));
            let sm = matmul(&s, square, false, &m, dims, false);
            let on = matmul(&x, kept, true, &sm, dims, false);
            let off = matmul(&x, kept, false, &on, (kept.1, columns), false);
            add(&mut m, -1.0, &off);

            let sm = matmul(&s, square, false, &m, dims, false);
            let metric = matmul(&m, dims, true, &sm, dims, false);
            let (values, mut vectors) = eigh(&metric, columns)?;
            let dropped = values.iter().filter(|&&x| x <= cut).count();
            let mut vectors = vectors.split_off(dropped * columns);
            for (vector, value) in vectors
                .chunks_exact_mut(columns.max(1))
                .zip(&values[dropped..])
            {
                vector.iter_mut().for_each(|x| *x /= value.sqrt());
            }
            let count = columns - dropped;
            x.extend(matmul(&m, dims, false, &vectors, (columns, count), false));
            spectra.push((values, count));
        }
        if let Some(swap) = swapped(pattern, n_active) {
            // The antisymmetric part is a zero operator, and is rounding.
            for column in x.chunks_exact_mut(rows.max(1)) {
                let turned: Vec<f64> = swap.iter().map(|&at| column[at]).collect();
                (column.iter_mut().zip(turned)).for_each(|(x, y)| *x = 0.5 * (*x + y));
            }
        }

        let kept = x.len() / rows.max(1);
        let dims = (rows, kept);
        // ⟨k|[F, k]⟩'s active part, and what F does to |0⟩.
        let ax = commuted(pattern, &x, rows, fock, n_active);
        let mut y = matmul(&s, square, false, &ax, dims, false);
        add(&mut y, 1.0, &matmul(change, square, false, &x, dims, false));
        let numbers = (0..kept)
            .map(|k| dot(&x[rows * k..][..rows], &y[rows * k..][..rows]))
            .collect();
        Ok(Self {
            pattern,
            rows,
            s,
            x,
            numbers,
            spectra,
        })
    }
}

/// The row of each operator of a block under its other name, `None` where
/// it has only one.
fn swapped(pattern: Pattern, n_active: usize) -> Option<Vec<usize>> {
    let twice = matches!(pattern.family, Family::Sijrs | Family::Srs | Family::Sij);
    let [cores, virtuals] = pattern.orders().map(<[bool]>::len);
    let class = pattern.family.classes()[0];
    let labels = inner(class, n_active);
    let turned = |at: usize| match class {
        Class::Sijrs => at,
        _ => at / n_active + n_active * (at % n_active),
    };
    twice.then(|| {
        (0..labels * virtuals * cores)
            .map(|row| {
                let (at, order) = (row % labels, row / labels);
                turned(at) + labels * (virtuals * cores - 1 - order)
            })
            .collect()
    })
}

/// `a x` with `[F, τ_n] = Σ_m τ_m a_mn` over the active labels, F's active
/// block `fock`: `+F` on a label that is created, `−F` on one annihilated.
fn commuted(pattern: Pattern, x: &[f64], rows: usize, fock: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    let mut first = 0;
    let [cores, virtuals] = pattern.orders().map(<[bool]>::len);
    for &class in pattern.family.classes() {
        let signs: &[f64] = match class {
            Class::Ia | Class::Sijrs => &[],
            Class::It | Class::Sijr => &[1.0],
            Class::At | Class::Srsi => &[-1.0],
            Class::Sij => &[1.0, 1.0],
            Class::Srs => &[-1.0, -1.0],
            Class::Sir => &[1.0, -1.0],
            Class::Sr => &[-1.0, 1.0, -1.0],
            Class::Si => &[1.0, 1.0, -1.0],
        };
        let last = first + inner(class, n) * cores * virtuals;
        let mut stride = if class == Class::Sir { 2 } else { 1 };
        for sign in signs {
            for column in (0..x.len()).step_by(rows.max(1)) {
                for row in first..last {
                    let digit = (row - first) / stride % n;
                    let base = column + row - digit * stride;
                    out[column + row] += (0..n)
                        .map(|m| sign * fock[digit + n * m] * x[base + m * stride])
                        .sum::<f64>();
                }
            }
            stride *= n;
        }
        first = last;
    }
    out
}

/// How many functions of a class are kept, and the metric's eigenvalues on
/// either side of the cut, where there are any.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Kept {
    /// The functions kept.
    pub count: usize,
    /// The largest eigenvalue that is not kept. For `Sijrs`, `Srs` and `Sij`
    /// a zero of the operators that are named twice is among them.
    pub below: Option<f64>,
    /// The least that is kept.
    pub above: Option<f64>,
}

/// The orthogonal operators `τ̃ = τ X` at one CI vector.
///
/// A key's **orthogonal vector** has [`Basis::len`] elements, the kept
/// functions of its orbits one after another; its order is this module's own.
#[derive(Clone, Debug)]
pub struct Basis {
    n_active: usize,
    blocks: Vec<Block>,
}

impl Basis {
    /// The blocks of a key, each with its orbits' virtual labels.
    fn parts(&self, key: Key) -> impl Iterator<Item = (&Block, Vec<Vec<usize>>)> {
        self.blocks
            .iter()
            .filter(move |b| {
                b.pattern.family == key.family && b.pattern.two_cores == key.two_orders
            })
            .map(move |b| (b, key.orbits(b.pattern)))
    }

    /// The length of a key's orthogonal vector.
    #[must_use]
    pub fn len(&self, key: &Key) -> usize {
        self.parts(*key)
            .map(|(b, orbits)| b.numbers.len() * orbits.len())
            .sum()
    }

    /// The elements of a key's orthogonal vector added up by the class of
    /// their function, one sum a class of the family.
    #[debug_requires(eq!(x.len(), self.len(key)), "x is the key's orthogonal vector")]
    #[must_use]
    pub fn sums(&self, key: &Key, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; key.family.classes().len()];
        let mut rest = x.iter();
        for (block, orbits) in self.parts(*key) {
            for _ in orbits {
                for (sum, (_, count)) in out.iter_mut().zip(&block.spectra) {
                    *sum += rest.by_ref().take(*count).sum::<f64>();
                }
            }
        }
        out
    }

    /// The lengths of a key's arrays, one a class.
    #[must_use]
    pub fn elements(&self, key: &Key) -> Vec<usize> {
        let orders = 1 + usize::from(key.two_orders);
        let of = |&class: &Class| key.externals() * inner(class, self.n_active) * orders;
        key.family.classes().iter().map(of).collect()
    }

    /// The functions kept over all of `keys`, by class.
    #[must_use]
    pub fn kept<'a>(&self, keys: impl IntoIterator<Item = &'a Key>) -> BTreeMap<Class, Kept> {
        let mut out: BTreeMap<Class, Kept> = BTreeMap::new();
        for key in keys {
            for (block, orbits) in self.parts(*key).filter(|x| !x.1.is_empty()) {
                for (&class, (values, count)) in key.family.classes().iter().zip(&block.spectra) {
                    let kept = out.entry(class).or_default();
                    kept.count += count * orbits.len();
                    let (low, high) = values.split_at(values.len() - count);
                    let below = kept.below.into_iter().chain(low.last().copied());
                    kept.below = below.reduce(f64::max);
                    let above = kept.above.into_iter().chain(high.first().copied());
                    kept.above = above.reduce(f64::min);
                }
            }
        }
        out
    }

    /// Raw amplitudes `X t`; `Sijrs`, `Srs` and `Sij` symmetric under the
    /// swap of their operators' two names, to the last bit.
    #[debug_requires(eq!(t.len(), self.len(key)), "t is the key's orthogonal vector")]
    #[must_use]
    pub fn to_raw(&self, key: &Key, t: &[f64]) -> Vec<Vec<f64>> {
        let mut rest = t;
        self.scattered(key, |block, orbits| {
            let kept = block.numbers.len();
            let part = rest.split_off(..kept * orbits).expect("t is as long");
            matmul(
                &block.x,
                (block.rows, kept),
                false,
                part,
                (kept, orbits),
                false,
            )
        })
    }

    /// `Xᵀ r` of a raw residual.
    #[debug_requires(self.holds(key, r), "r is the key's arrays")]
    #[must_use]
    pub fn to_orthogonal(&self, key: &Key, r: &[Vec<f64>]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.len(key));
        for (block, orbits) in self.parts(*key) {
            let part = self.gathered(key, block, &orbits, r);
            let kept = block.numbers.len();
            let dims = (block.rows, orbits.len());
            out.extend(matmul(
                &block.x,
                (block.rows, kept),
                true,
                &part,
                dims,
                false,
            ));
        }
        out
    }

    /// `S t` of raw amplitudes, the overlaps `⟨0|τ_ρ† T|0⟩`.
    #[debug_requires(self.holds(key, t), "t is the key's arrays")]
    #[must_use]
    pub fn overlaps(&self, key: &Key, t: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut parts = self.parts(*key);
        self.scattered(key, |block, count| {
            let (_, orbits) = parts.next().expect("the same blocks");
            let part = self.gathered(key, block, &orbits, t);
            let square = (block.rows, block.rows);
            matmul(&block.s, square, false, &part, (block.rows, count), false)
        })
    }

    /// `Xᵀ S t`: the kept part of `T|0⟩` for raw amplitudes `t`, which can be
    /// another CI vector's.
    #[debug_requires(self.holds(key, t), "t is the key's arrays")]
    #[must_use]
    pub fn project(&self, key: &Key, t: &[Vec<f64>]) -> Vec<f64> {
        self.to_orthogonal(key, &self.overlaps(key, t))
    }

    /// `d_k = ⟨0|τ̃_k† F τ̃_k|0⟩ − ⟨0|F|0⟩`, as an orthogonal vector: `virtuals`
    /// is F's diagonal in the key's orbitals, `core` that of each of its core
    /// labels, i twice at (i, i). There is no floor under it here.
    #[debug_requires(eq!(core.len(), key.family.cores()), "one energy a core label")]
    #[debug_requires(eq!(virtuals.len(), key.virtuals), "one energy a virtual orbital")]
    #[must_use]
    pub fn denominators(&self, key: &Key, core: &[f64], virtuals: &[f64]) -> Vec<f64> {
        let core: f64 = core.iter().sum();
        let mut out = Vec::with_capacity(self.len(key));
        for (block, orbits) in self.parts(*key) {
            for labels in orbits {
                let external = labels.iter().map(|&r| virtuals[r]).sum::<f64>() - core;
                out.extend(block.numbers.iter().map(|x| external + x));
            }
        }
        out
    }

    fn holds(&self, key: &Key, arrays: &[Vec<f64>]) -> bool {
        let lengths: Vec<usize> = arrays.iter().map(Vec::len).collect();
        lengths == self.elements(key)
    }

    /// Calls `each` with the array and the place in it of each row of a
    /// block at one orbit.
    fn rows(&self, key: &Key, block: &Block, labels: &[usize], mut each: impl FnMut(usize, usize)) {
        let [cores, virtuals] = block.pattern.orders();
        let externals = key.externals();
        for (at, &class) in key.family.classes().iter().enumerate() {
            let inner = inner(class, self.n_active);
            for order in 0..cores.len() {
                for &turned in virtuals {
                    let join = |low: usize, r: &usize| low * key.virtuals + r;
                    // [r, s], r fastest; turned, [s, r].
                    let external = if turned {
                        labels.iter().fold(0, join)
                    } else {
                        labels.iter().rev().fold(0, join)
                    };
                    for k in 0..inner {
                        each(at, external + externals * (k + inner * order));
                    }
                }
            }
        }
    }

    /// The rows of a block, one column an orbit.
    fn gathered(
        &self,
        key: &Key,
        block: &Block,
        orbits: &[Vec<usize>],
        arrays: &[Vec<f64>],
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(block.rows * orbits.len());
        for labels in orbits {
            self.rows(key, block, labels, |array, at| out.push(arrays[array][at]));
        }
        out
    }

    /// The key's arrays from each block's rows, one column an orbit; `made`
    /// has the block and the number of its orbits.
    fn scattered(
        &self,
        key: &Key,
        mut made: impl FnMut(&Block, usize) -> Vec<f64>,
    ) -> Vec<Vec<f64>> {
        let mut out: Vec<Vec<f64>> = self.elements(key).iter().map(|&n| vec![0.0; n]).collect();
        for (block, orbits) in self.parts(*key) {
            let mut values = made(block, orbits.len()).into_iter();
            for labels in &orbits {
                self.rows(key, block, labels, |array, at| {
                    out[array][at] = values.next().expect("one value a row");
                });
            }
        }
        out
    }
}
