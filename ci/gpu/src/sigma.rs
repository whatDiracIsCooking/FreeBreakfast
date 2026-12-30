//! σ = Hc and diag(H) for a determinant CI vector over two device string
//! sets, from the active-space integrals as plain arrays, with the 1-RDM
//! over the same tables.
//!
//! The port of `cpp-final:src/ci/sigma`, in fp64
//! alone (`docs/casscf.md`, "The decisions").
//!
//! **H is written with the one-electron part absorbed**,
//!
//! ```text
//! H = E_core + Σ_tw k_tw E_tw + ½ Σ_tuvw (tu|vw) E_tu E_vw
//! k_tw = h_tw − ½ Σ_u (tu|uw)
//! ```
//!
//! `E_tu = E^α_tu + E^β_tu` the spin-summed excitation operator, so the
//! α–α, β–β and α–β terms all come through the replacement lists with
//! nothing spin-specific. **The layout is `fci.direct_spin1`'s**:
//! determinant `(I_α, I_β)` is element `I_α n_β + I_β`, the strings in
//! PySCF's order ([`crate::strings`]), so a vector compares with PySCF's
//! element for element.
//!
//! **A product is two gathers and a gemm**, one vector of a block at a
//! time ([`Sigma::apply`]):
//!
//! 1. a gather, one thread a determinant K, of
//!    `D_K[vw] = (E_vw c)_K + (E_wv c)_K` over K's α and β lists, packed
//!    over the pairs `v ≥ w`, `P = n (n + 1) / 2` of them, since `(tu|vw)`
//!    is symmetric in each pair;
//! 2. one gemm a chunk of determinants, `G = D [½ (tu|vw) | k_vw]`, whose
//!    last column is the one-electron term;
//! 3. a gather, one thread a determinant I, of
//!    `σ_I = E_core c_I + G_I[P] + Σ s G_J[pq]` over I's own lists, since
//!    `⟨I|E_qp|J⟩ = ⟨J|E_pq|I⟩`.
//!
//! No thread writes another's element, so nothing is atomic and a run's
//! result does not depend on scheduling. Its scratch is G for one vector's
//! rows and D for one chunk of them ([`Sigma::scratch_len`]), the caller's
//! step scratch: it does not grow with the block.
//!
//! **Past the scratch it is handed, G goes a block of strings at a time**,
//! since G for one vector is what stops an active space past about
//! CAS(13,13) from fitting. Row I = (a, b) reads G at (a, b′) over its β
//! links and at (a′, b) over its α links, so the G of an *α block*, the
//! rows whose α string is in `[first, first + count)` against every β
//! string, holds what those rows' β links read, and a *β block*'s what
//! its rows' α links read. In the full layout σ is zeroed and made in two
//! passes, α blocks then β blocks, each block running the first gather and
//! the gemm over its own rows and adding to σ what its G serves, E_core's
//! and the one-electron term with the β links'. In [`Layout::Symmetric`]
//! one pass does: a block S of the one set holds G over the unpacked
//! determinants (s, x), and since G is symmetric under the swap, a triangle
//! row (a, b) reads its β links' G there when a ∈ S and its α links' when
//! b ∈ S. Each thread still owns its row, so the result differs from the
//! whole G's only in the order the same terms are summed, and the gather
//! and the gemm run twice over (each pass covers every determinant once,
//! the symmetric layout's unpacked). The block is the most strings whose G
//! and D fit the scratch; under one string's
//! ([`SigmaSpans::block_scratch_len`]) the product is refused
//! `Unsupported`, and while the whole G fits nothing changes, to the bit.
//! A restricted space is not blocked: it takes the whole G. The 1-RDM's D
//! chunk shrinks to its scratch the same way.
//!
//! **[`Layout::Symmetric`] halves the work when `N_α = N_β`.** Over one
//! set for both spins, the swap of the two strings commutes with H, and a
//! singlet's vector is symmetric under it, so only the triangle
//! `I_α ≥ I_β` is held and computed, each off-diagonal element scaled by
//! √2, which makes the packing an isometry: the plain dot product, and
//! with it H's symmetry, are kept, and a solver runs on packed vectors as
//! it stands. A link to a determinant below the triangle reads its mirror.
//! [`pack`] and [`unpack`] move a block between the two layouts.
//!
//! **Over a restricted space** (`docs/rasscf.md`, "The space";
//! [`SigmaSpans::restricted`]) a vector is the concatenation of the
//! space's class-pair blocks ([`Space`]), and the first gather runs over
//! the rows of the **extended space**, one hole fewer in RAS1 than its
//! least and one more than its most, and one more electron in RAS3: every
//! K with `⟨K|E_vw|c⟩ ≠ 0` for c in the space is one of them, so the sum
//! through K is complete. G is over the extended rows, and the second gather writes σ over the space's own. A row's
//! determinant is found by a search over its space's block firsts, and a
//! target's element through the class-pair lookup, a target outside the
//! space it reads skipped: the tables are the α set's device copy's
//! ([`DeviceStringSet::upload_space`]). A space of one block over two
//! one-class sets, a CAS, takes the plain path and its numbers, and
//! [`Layout::Symmetric`] over any other is a caller's error.
//!
//! **diag(H)** is Slater–Condon's diagonal rule over each determinant's
//! occupied spin orbitals, α ascending then β ascending, `i < j`:
//! `E_core + Σ_i h_ii + Σ_{i<j} [(ii|jj) − δ_{σ_i σ_j} (ij|ji)]`, summed in
//! that order ([`Sigma::diagonal`]).
//!
//! **The 1-RDM** `γ_vw = ⟨c|E_vw|c⟩ = Σ_K c_K D_K[vw]` is the first
//! gather and a gemv a chunk, then an unpacking of the packed sums, which
//! are `2 γ_vw` off the diagonal ([`Sigma::rdm1`]). It reads only the
//! lists, so it needs no integrals.
//!
//! **It is the solver's operator** (`fb_recipes::LinearOperator`) through
//! a closure over [`Sigma::apply`], which the trait's blanket impl makes
//! one, holding the two sets, the layout and the scratch: the trait's
//! product is a block of columns on gpu0, as `apply`'s is. It has no fp32
//! product, so asked for one it gives its fp64 one (`docs/casscf.md`, "The
//! decisions").
//!
//! The tables are set once and the integrals as often as needed: a
//! [`Sigma`] holds the packed contraction and the diagonal's terms in one
//! tenant of its caller's step scratch, laid out in `mem_budget`
//! ([`SigmaSpans::new`]) and carved once a body ([`SigmaSpans::carve`]),
//! and [`Sigma::set_integrals`] rewrites them through a staging host end,
//! as a CASSCF does each macro-iteration. The two [`DeviceStringSet`]s are
//! handed to every call, read in place.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout as Scratch, Lease, Span, rows_under, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, OP_N, OP_T, Pending, Stream, part,
    part_mut, split_at_mut,
};

use crate::launch::sigma as launch;
pub use crate::launch::sigma::{pack, unpack};
use crate::strings::{DeviceStringSet, MAX_CLASSES, Space, StringSet};

/// The bytes of D one chunk of determinants may take: big enough that the
/// gemm over a chunk is a wide one, small enough that G dominates the
/// scratch. The C++ tree's.
pub(crate) const CHUNK_BYTES: usize = 64 << 20;

/// How a device CI vector is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Every determinant `(I_α, I_β)`, element `I_α n_β + I_β`:
    /// `fci.direct_spin1`'s layout.
    Full,
    /// A vector over one set for both spins, symmetric under the swap of
    /// the two strings, `c(I_α, I_β) = c(I_β, I_α)`, as every state of even
    /// S is: only the triangle `I_α ≥ I_β`, element
    /// `I_α (I_α + 1) / 2 + I_β`, each off-diagonal one scaled by √2. A set
    /// of m strings packs to `m (m + 1) / 2`.
    Symmetric,
}

/// What a [`Sigma`] is over and its table's place in the caller's step
/// scratch: laid out in `mem_budget` ([`SigmaSpans::new`]), where a
/// layout asks its sizes, and carved once a body ([`SigmaSpans::carve`]).
pub struct SigmaSpans {
    table: Span<f64>,
    n: usize,
    /// Each set's strings and its lists' words, α then β.
    shape: [(usize, usize); 2],
    /// The dimensions of a restricted space and of its extended space;
    /// `None` for the plain layout.
    space: Option<[usize; 2]>,
}

impl SigmaSpans {
    /// A sigma over every determinant of `alpha`'s and `beta`'s strings,
    /// a CAS, its integrals' table the next tenant of `device`.
    ///
    /// # Errors
    /// `InvalidConfig` for two sets over different orbital counts, or over
    /// none, or for more determinants than an `int32_t` counts, which the
    /// kernels and the gemm index with.
    #[debug_requires(
        eq!(alpha.classes().len(), 1) && eq!(beta.classes().len(), 1),
        "a CAS's one-class sets; a restricted space's sigma is SigmaSpans::restricted"
    )]
    pub fn new(device: &mut Scratch, alpha: &StringSet, beta: &StringSet) -> Result<Self> {
        Self::over(device, alpha, beta, None)
    }

    /// [`new`](SigmaSpans::new)'s checks and table over a space of
    /// `dimensions`, the space's and the extended space's, or the plain
    /// layout's every determinant, whose count the check bounds.
    fn over(
        device: &mut Scratch,
        alpha: &StringSet,
        beta: &StringSet,
        dimensions: Option<[usize; 2]>,
    ) -> Result<Self> {
        let n = alpha.n_orbitals();
        if beta.n_orbitals() != n {
            return Err(Error::config(format!(
                "ci sigma: alpha strings span {n} orbitals, beta {}",
                beta.n_orbitals()
            )));
        }
        if n == 0 {
            return Err(Error::config("ci sigma: the strings span no orbitals"));
        }
        if dimensions.is_none() && alpha.count() as u64 * beta.count() as u64 > i32::MAX as u64 {
            return Err(Error::config(format!(
                "ci sigma: {} x {} determinants is more than an int32_t counts",
                alpha.count(),
                beta.count()
            )));
        }
        let shape = [alpha, beta].map(|s| (s.count(), s.count() * s.per_string()));
        Ok(Self {
            table: device.span(table_len(n)),
            n,
            shape,
            space: dimensions,
        })
    }

    /// A sigma over `space`, a restricted space of `alpha`'s and `beta`'s
    /// strings, and `extended`, its extended space over the same sets
    /// (`docs/rasscf.md`, "The space"), its integrals' table the next
    /// tenant of `device`. A space of one block over two one-class sets is
    /// [`new`](SigmaSpans::new)'s.
    ///
    /// ```
    /// use fb_ci::sigma::{Layout, SigmaSpans};
    /// use fb_ci::strings::{Space, StringSet};
    /// use fb_core_gpu::budget::Layout as Scratch;
    ///
    /// let set = StringSet::restricted(6, 2, 2, 2, 2, 2).unwrap();
    /// let space = Space::new(&set, &set, 0, 1, 1).unwrap();
    /// let extended = Space::new(&set, &set, 0, 2, 2).unwrap();
    /// let sigma = SigmaSpans::restricted(&mut Scratch::new(), &set, &set, (&space, &extended))
    ///     .unwrap();
    /// assert_eq!(sigma.dim(Layout::Full), 17);
    /// // G over the 93 extended rows, D for every one of them.
    /// assert_eq!(sigma.scratch_len(Layout::Full), 93 * 22 + 93 * 21);
    /// ```
    ///
    /// # Errors
    /// [`new`](SigmaSpans::new)'s, and `InvalidConfig` for a set of more
    /// classes than the one byte a string the device tables name.
    #[debug_requires(
        space.classes() == (alpha.classes(), beta.classes())
            && extended.classes() == (alpha.classes(), beta.classes()),
        "the space and its extended space are over these sets"
    )]
    #[debug_requires(
        le!(space.dimension(), extended.dimension()),
        "the extended space holds the space"
    )]
    pub fn restricted(
        device: &mut Scratch,
        alpha: &StringSet,
        beta: &StringSet,
        (space, extended): (&Space, &Space),
    ) -> Result<Self> {
        for set in [alpha, beta] {
            if set.classes().len() > MAX_CLASSES {
                return Err(Error::config(format!(
                    "ci sigma: {} classes of strings, past the {MAX_CLASSES} a byte names",
                    set.classes().len()
                )));
            }
        }
        let cas = alpha.classes().len() == 1 && beta.classes().len() == 1;
        let dimensions = (!(cas && space.blocks().len() == 1))
            .then(|| [space.dimension(), extended.dimension()]);
        Self::over(device, alpha, beta, dimensions)
    }

    /// The doubles of the staging [`Sigma::set_integrals`] takes.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        table_len(self.n)
    }

    /// The operator's dimension: every determinant, or for
    /// [`Layout::Symmetric`] the triangle's; over a restricted space, the
    /// space's.
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[must_use]
    pub fn dim(&self, layout: Layout) -> usize {
        rows(self.shape, self.space, layout)[0]
    }

    /// The doubles of step scratch [`Sigma::apply`] and [`Sigma::rdm1`]
    /// take in `layout`: G for one vector's rows, `dim (P + 1)`, or over a
    /// restricted space the extended space's rows, and D for one chunk of
    /// them, at most 64 MiB.
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[must_use]
    pub fn scratch_len(&self, layout: Layout) -> usize {
        scratch_doubles(self.n, rows(self.shape, self.space, layout)[1])
    }

    /// The doubles of step scratch with which [`Sigma::apply`] forms G a
    /// block of at least `strings` strings at a time in `layout`, at most
    /// [`scratch_len`](SigmaSpans::scratch_len)'s: at one string the least
    /// `apply` runs with, under which it is refused `Unsupported`. A
    /// restricted space is not blocked, and takes `scratch_len`'s whatever
    /// `strings`.
    ///
    /// ```
    /// use fb_ci::sigma::{Layout, SigmaSpans};
    /// use fb_ci::strings::StringSet;
    /// use fb_core_gpu::budget::Layout as Scratch;
    ///
    /// // CAS(6,6) over (3, 3): 20 strings a spin, 21 pairs; one string's
    /// // block is its 20 rows' G and D.
    /// let set = StringSet::new(6, 3).unwrap();
    /// let sigma = SigmaSpans::new(&mut Scratch::new(), &set, &set).unwrap();
    /// assert_eq!(sigma.block_scratch_len(Layout::Full, 1), 20 * 22 + 20 * 21);
    /// assert_eq!(sigma.block_scratch_len(Layout::Symmetric, 20), 210 * 22 + 210 * 21);
    /// ```
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[must_use]
    pub fn block_scratch_len(&self, layout: Layout, strings: usize) -> usize {
        let whole = self.scratch_len(layout);
        if self.space.is_some() {
            return whole;
        }
        block_doubles(self.n, self.shape, layout, strings).min(whole)
    }

    /// The sigma, its table carved from `scratch` on GPU `gpu` and not yet
    /// filled.
    ///
    /// # Panics
    /// If the table meets a tenant already carved from `scratch`.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>, gpu: usize) -> Sigma<'a> {
        Sigma {
            table: scratch.device(gpu, self.table),
            n: self.n,
            shape: self.shape,
            space: self.space,
            e_core: 0.0,
            ready: false,
        }
    }
}

/// The doubles of the integrals' table over n orbitals.
fn table_len(n: usize) -> usize {
    let p = triangle_len(n);
    p * (p + 1) + n * (1 + 2 * n)
}

/// The rows of a vector over sets of `shape` in `layout`, and the rows G
/// and D run over: the plain layout's every determinant or triangle twice,
/// or a restricted space's dimension and its extended space's.
fn rows(shape: [(usize, usize); 2], space: Option<[usize; 2]>, layout: Layout) -> [usize; 2] {
    let [(m, _), (m_b, _)] = shape;
    space.unwrap_or(match layout {
        Layout::Full => [m * m_b; 2],
        Layout::Symmetric => [triangle_len(m); 2],
    })
}

/// The rows of one chunk of D, over `rows` of them.
fn chunk(n: usize, rows: usize) -> usize {
    let per_row = size_of::<f64>() * triangle_len(n);
    rows_under(CHUNK_BYTES, per_row, rows)
}

/// [`SigmaSpans::scratch_len`]'s doubles: G and a chunk of D over `rows`.
fn scratch_doubles(n: usize, rows: usize) -> usize {
    rows * (triangle_len(n) + 1) + chunk(n, rows) * triangle_len(n)
}

/// One pass of string blocks over a product's rows.
#[derive(Clone, Copy)]
struct Pass {
    /// Whether the pass's blocks are of β strings, else of α.
    beta_major: bool,
    /// The strings of the blocks' spin.
    major: usize,
    /// The strings of the other spin.
    minor: usize,
}

/// The string-block passes of a product in `layout` over sets of `shape`,
/// and how many of the two there are: the full layout's α blocks then β
/// blocks, the symmetric one's blocks of its one set.
fn passes(shape: [(usize, usize); 2], layout: Layout) -> ([Pass; 2], usize) {
    let [(m_a, _), (m_b, _)] = shape;
    let alpha = Pass {
        beta_major: false,
        major: m_a,
        minor: m_b,
    };
    let beta = Pass {
        beta_major: true,
        major: m_b,
        minor: m_a,
    };
    match layout {
        Layout::Full => ([alpha, beta], 2),
        Layout::Symmetric => ([alpha; 2], 1),
    }
}

/// The doubles of a block of `strings` strings, at least one and at most
/// a pass's every one, in the widest of `layout`'s passes over sets of
/// `shape`: its G and a chunk of its D.
fn block_doubles(n: usize, shape: [(usize, usize); 2], layout: Layout, strings: usize) -> usize {
    let (passes, count) = passes(shape, layout);
    passes[..count]
        .iter()
        .map(|pass| scratch_doubles(n, strings.clamp(1, pass.major) * pass.minor))
        .fold(0, usize::max)
}

/// The most strings, at most `major`, whose block of `minor` rows a string
/// has its G and D within `len` doubles; 0 when not one string's does.
fn block_width(n: usize, major: usize, minor: usize, len: usize) -> usize {
    // scratch_doubles grows with the rows.
    widest_in(0, major, |w| scratch_doubles(n, w * minor) <= len).unwrap_or(0)
}

/// The two sets' device copies and the layout a product runs over.
#[derive(Clone, Copy)]
struct Sets<'a> {
    alpha: &'a DeviceStringSet<'a>,
    beta: &'a DeviceStringSet<'a>,
    layout: Layout,
}

/// σ = Hc, diag(H) and the 1-RDM on one GPU, over two string sets'
/// device copies (the module's conventions), its table a tenant of the
/// caller's step scratch ([`SigmaSpans::carve`]).
pub struct Sigma<'a> {
    /// `P (P + 1)`, column-major: column `pair(t, u)` is `½ (tu|vw)` down
    /// the rows `pair(v, w)`, and the last column `k_vw`; then `n + 2 n²`:
    /// `h_ii`, `(ii|jj)` and `(ij|ji)`, each `n × n` row-major.
    table: DeviceScratch<'a, f64>,
    n: usize,
    /// Each set's strings and its lists' words, α then β.
    shape: [(usize, usize); 2],
    /// [`SigmaSpans`]'s.
    space: Option<[usize; 2]>,
    e_core: f64,
    /// Whether [`Sigma::set_integrals`] has enqueued integrals.
    ready: bool,
}

impl Sigma<'_> {
    /// The doubles of the staging [`Sigma::set_integrals`] takes.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        table_len(self.n)
    }

    /// The operator's dimension: every determinant, or for
    /// [`Layout::Symmetric`] the triangle's; over a restricted space, the
    /// space's.
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[must_use]
    pub fn dim(&self, layout: Layout) -> usize {
        rows(self.shape, self.space, layout)[0]
    }

    /// [`SigmaSpans::scratch_len`]: the doubles of step scratch
    /// [`Sigma::apply`] and [`Sigma::rdm1`] take in `layout`.
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[must_use]
    pub fn scratch_len(&self, layout: Layout) -> usize {
        scratch_doubles(self.n, rows(self.shape, self.space, layout)[1])
    }

    /// Which of the α copy's spaces a launch's rows and read vector are
    /// over, or `None` for the plain layout.
    pub(crate) fn over(&self, rows: usize, read: usize) -> Option<launch::Spaces> {
        self.space.map(|_| launch::Spaces { rows, read })
    }

    /// What a launch over `sets` runs over.
    fn sector<'a>(&self, sets: Sets<'a>) -> launch::Sector<'a> {
        launch::Sector {
            n: self.n,
            alpha: sets.alpha,
            beta: sets.beta,
            symmetric: sets.layout == Layout::Symmetric,
        }
    }

    /// Enqueue on `stream` the upload of an H over these strings, written
    /// into `staging` first: `e_core`, the constant (nuclear repulsion and
    /// the frozen core's energy); `h_eff`, `n × n` row-major and symmetric,
    /// the one-electron operator over the active orbitals, the core's mean
    /// field included; and `eri`, `n⁴` row-major `(t, u, v, w)`, chemists'
    /// order `(tu|vw)`, real with the 8-fold symmetry. The [`Pending`]
    /// holds `staging` until its wait; the calls after it on `stream` see
    /// the new integrals.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[debug_requires(
        eq!(h_eff.len(), self.n * self.n) && eq!(eri.len(), self.n.pow(4)),
        "h_eff is n × n and eri n⁴"
    )]
    #[debug_requires(le!(self.staging_len(), staging.len()), "the staging holds the table")]
    pub fn set_integrals<'s, H>(
        &mut self,
        stream: &'s Stream,
        e_core: f64,
        h_eff: &[f64],
        eri: &[f64],
        mut staging: H,
    ) -> Result<Pending<'s, H>>
    where
        H: HostSlice<f64> + std::ops::DerefMut<Target = [f64]>,
    {
        let n = self.n;
        let p = triangle_len(n);
        let at = |t: usize, u: usize, v: usize, w: usize| eri[((t * n + u) * n + v) * n + w];
        let pair = |t: usize, u: usize| lower_index(t, u);
        let (contraction, terms) = staging[..self.staging_len()].split_at_mut(p * (p + 1));
        for v in 0..n {
            for w in 0..=v {
                let row = pair(v, w);
                for t in 0..n {
                    for u in 0..=t {
                        contraction[pair(t, u) * p + row] = 0.5 * at(t, u, v, w);
                    }
                }
                let sum: f64 = (0..n).map(|u| at(v, u, u, w)).sum();
                contraction[p * p + row] = h_eff[v * n + w] - 0.5 * sum;
            }
        }
        for i in 0..n {
            terms[i] = h_eff[i * n + i];
            for j in 0..n {
                terms[n + i * n + j] = at(i, i, j, j);
                terms[n + n * n + i * n + j] = at(i, j, j, i);
            }
        }
        let pending = stream.upload(&mut self.table, staging)?;
        self.e_core = e_core;
        self.ready = true;
        Ok(pending)
    }

    /// `Y = H X` for the blocks `x` and `y`, each `dim(layout) × k`
    /// column-major side by side, on `gpu`'s stream with its BLAS: the
    /// module's three steps, one vector at a time, in `scratch`: the
    /// library's [`fb_ci_gather_d`](crate::fb_ci_gather_d), the gemm and
    /// [`fb_ci_sigma_from_g`](crate::fb_ci_sigma_from_g). Over one
    /// set for both spins, [`Layout::Symmetric`] takes and gives vectors
    /// symmetric under the swap of the two strings, packed. Over a
    /// restricted space, D and G run over the extended space's rows and σ
    /// over the space's, the tables `alpha`'s. A `scratch` shorter than
    /// [`scratch_len`](Sigma::scratch_len) forms G a block of strings at a
    /// time, the most whose G and D it holds (the module's).
    ///
    /// # Errors
    /// The failure of an enqueue, a launch or the gemm; `Unsupported` for a
    /// `scratch` under one string's block
    /// ([`SigmaSpans::block_scratch_len`]), or over a restricted space under
    /// the whole G.
    #[debug_requires(self.ready, "set_integrals before")]
    #[debug_requires(
        eq!(alpha.n_orbitals(), self.n) && eq!(beta.n_orbitals(), self.n)
            && eq!((alpha.strings().len(), alpha.replacements().len()), self.shape[0])
            && eq!((beta.strings().len(), beta.replacements().len()), self.shape[1]),
        "the sets this sigma was made for"
    )]
    #[debug_requires(
        self.space.is_none() || alpha.dimensions() == self.space,
        "alpha carries the tables of this sigma's space"
    )]
    #[requires(
        layout == Layout::Full || self.shape[0] == self.shape[1],
        "the symmetric layout is over one set for both spins"
    )]
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[debug_requires(
        eq!(x.len() % self.dim(layout), 0) && eq!(y.len(), x.len()),
        "x and y are blocks of whole vectors"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the two sets, the blocks and the scratch"
    )]
    pub fn apply(
        &self,
        gpu: &GpuResources,
        alpha: &DeviceStringSet,
        beta: &DeviceStringSet,
        layout: Layout,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let sets = Sets {
            alpha,
            beta,
            layout,
        };
        self.shifted_by(gpu, sets, x, y, scratch, |_| 0.0)
    }

    /// [`Sigma::apply`] less a constant a vector, `Y_j = (H − shifts[j])
    /// X_j`: the shift joins `e_core` in the one term the kernel scales
    /// each `c_I` by, `(e_core − shifts[j]) c_I`, so a shift near H's
    /// eigenvalues takes the constant out before the product rounds. `H
    /// X − E X` from [`Sigma::apply`] then a gemm rounds at about ε |E|
    /// ‖X‖, the total energy's size, past the difference's own
    /// (3e-11 at E ≈ −113 hartree on a vector of norm 1.3e3).
    /// Its scratch is [`Sigma::apply`]'s.
    ///
    /// # Errors
    /// [`Sigma::apply`]'s.
    #[debug_requires(self.ready, "set_integrals before")]
    #[debug_requires(
        eq!(alpha.n_orbitals(), self.n) && eq!(beta.n_orbitals(), self.n)
            && eq!((alpha.strings().len(), alpha.replacements().len()), self.shape[0])
            && eq!((beta.strings().len(), beta.replacements().len()), self.shape[1]),
        "the sets this sigma was made for"
    )]
    #[debug_requires(
        self.space.is_none() || alpha.dimensions() == self.space,
        "alpha carries the tables of this sigma's space"
    )]
    #[requires(
        layout == Layout::Full || self.shape[0] == self.shape[1],
        "the symmetric layout is over one set for both spins"
    )]
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[debug_requires(
        eq!(x.len() % self.dim(layout), 0) && eq!(y.len(), x.len()),
        "x and y are blocks of whole vectors"
    )]
    #[debug_requires(
        eq!(shifts.len() * self.dim(layout), x.len()),
        "a shift a vector"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the two sets, the blocks, the scratch and the shifts"
    )]
    pub fn apply_shifted(
        &self,
        gpu: &GpuResources,
        alpha: &DeviceStringSet,
        beta: &DeviceStringSet,
        layout: Layout,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        shifts: &[f64],
    ) -> Status {
        let sets = Sets {
            alpha,
            beta,
            layout,
        };
        self.shifted_by(gpu, sets, x, y, scratch, |j| shifts[j])
    }

    /// [`Sigma::apply`]'s and [`Sigma::apply_shifted`]'s body, vector j
    /// less `shift(j)`.
    fn shifted_by(
        &self,
        gpu: &GpuResources,
        sets: Sets<'_>,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        shift: impl Fn(usize) -> f64,
    ) -> Status {
        let of = self.sector(sets);
        let (n, p) = (self.n, triangle_len(self.n));
        // The vector's rows, and G's and D's: the extended space's over a
        // restricted one, else the same.
        let [rows, extended] = rows(self.shape, self.space, sets.layout);
        if scratch.len() < scratch_doubles(n, extended) {
            return self.blocked(gpu, sets, x, y, scratch, shift);
        }
        let chunk = chunk(n, extended);
        let contraction = part(&self.table, 0, p * (p + 1));
        let (mut g, mut d) = split_at_mut(scratch, extended * (p + 1));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "SigmaSpans::over refuses the rows of two sets past an i32, Space::new a dimension, and apply's contract holds the symmetric layout's triangle under them; p is 2080 at most"
        )]
        let (pi, ldg) = (p as i32, extended as i32);
        for j in 0..x.len() / rows {
            let xj = part(x, j * rows, rows);
            let mut yj = part_mut(y, j * rows, rows);
            for begin in (0..extended).step_by(chunk) {
                let count = chunk.min(extended - begin);
                let mut dc = part_mut(&mut d, 0, count * p);
                gpu.stream().zero(&mut dc)?;
                let filled = launch::Rows { begin, count };
                launch::gather_d(gpu, of, self.over(1, 0), filled, false, &xj, &mut dc)?;
                // G's rows [begin, begin + count) of every column, at
                // leading dimension `extended`.
                let mut gc = part_mut(&mut g, begin, extended * p + count);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "gather_d's contract on the rows' end"
                )]
                let ci = count as i32;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ci,
                    pi + 1,
                    pi,
                    1.0,
                    &dc,
                    ci,
                    &contraction,
                    pi,
                    0.0,
                    &mut gc,
                    ldg,
                )?;
            }
            let e_core = self.e_core - shift(j);
            launch::sigma_from_g(gpu, of, self.over(0, 1), e_core, &xj, &g, &mut yj)?;
        }
        Ok(())
    }

    /// [`Sigma::shifted_by`] over a scratch short of the whole G: the
    /// layout's passes of string blocks (the module's), σ zeroed and each
    /// block adding what its G serves.
    fn blocked(
        &self,
        gpu: &GpuResources,
        sets: Sets<'_>,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        shift: impl Fn(usize) -> f64,
    ) -> Status {
        let layout = sets.layout;
        if self.space.is_some() {
            return Err(Error::unsupported(format!(
                "ci sigma: a restricted space's G is not blocked, and {} doubles of scratch \
                 are under its {}",
                scratch.len(),
                self.scratch_len(layout)
            )));
        }
        let of = self.sector(sets);
        let (n, p) = (self.n, triangle_len(self.n));
        let rows = self.dim(layout);
        let (passes, count) = passes(self.shape, layout);
        let passes = &passes[..count];
        let mut widths = [0; 2];
        for (width, pass) in widths.iter_mut().zip(passes) {
            *width = block_width(n, pass.major, pass.minor, scratch.len());
            if *width == 0 {
                return Err(Error::unsupported(format!(
                    "ci sigma: {} doubles of scratch are under one string's block, {}",
                    scratch.len(),
                    block_doubles(n, self.shape, layout, 1)
                )));
            }
        }
        let contraction = part(&self.table, 0, p * (p + 1));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "a StringSet spans 64 orbitals at most, so p is 2080 at most"
        )]
        let pi = p as i32;
        for j in 0..x.len() / rows {
            let xj = part(x, j * rows, rows);
            let mut yj = part_mut(y, j * rows, rows);
            gpu.stream().zero(&mut yj)?;
            for (pass, &width) in passes.iter().zip(&widths) {
                for first in (0..pass.major).step_by(width) {
                    let strings = width.min(pass.major - first);
                    let block = strings * pass.minor;
                    let string_block = launch::Block {
                        beta_major: pass.beta_major,
                        first,
                        count: strings,
                    };
                    let chunk = chunk(n, block);
                    let (mut g, mut d) = split_at_mut(scratch, block * (p + 1));
                    for begin in (0..block).step_by(chunk) {
                        let count = chunk.min(block - begin);
                        let mut dc = part_mut(&mut d, 0, count * p);
                        gpu.stream().zero(&mut dc)?;
                        let filled = launch::Rows { begin, count };
                        launch::gather_d_strings(gpu, of, string_block, filled, &xj, &mut dc)?;
                        // The block's G rows [begin, begin + count) of every
                        // column, at leading dimension `block`.
                        let mut gc = part_mut(&mut g, begin, block * p + count);
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_possible_wrap,
                            reason = "a block is at most the two sets' determinants, which SigmaSpans::over refuses past an i32, and its rows are within it"
                        )]
                        let (ci, ldg) = (count as i32, block as i32);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ci,
                            pi + 1,
                            pi,
                            1.0,
                            &dc,
                            ci,
                            &contraction,
                            pi,
                            0.0,
                            &mut gc,
                            ldg,
                        )?;
                    }
                    let e_core = self.e_core - shift(j);
                    launch::sigma_from_g_strings(gpu, of, string_block, e_core, &xj, &g, &mut yj)?;
                }
            }
        }
        Ok(())
    }

    /// diag(H) into `diagonal`, every determinant's in the full layout, or
    /// the space's over a restricted one, by the module's rule and in its
    /// order, on `gpu`'s stream: the library's
    /// [`fb_ci_diagonal`](crate::fb_ci_diagonal).
    ///
    /// # Errors
    /// The launch's failure.
    #[debug_requires(self.ready, "set_integrals before")]
    #[debug_requires(
        eq!(alpha.n_orbitals(), self.n) && eq!(beta.n_orbitals(), self.n)
            && eq!((alpha.strings().len(), alpha.replacements().len()), self.shape[0])
            && eq!((beta.strings().len(), beta.replacements().len()), self.shape[1]),
        "the sets this sigma was made for"
    )]
    #[debug_requires(
        self.space.is_none() || alpha.dimensions() == self.space,
        "alpha carries the tables of this sigma's space"
    )]
    pub fn diagonal(
        &self,
        gpu: &GpuResources,
        alpha: &DeviceStringSet,
        beta: &DeviceStringSet,
        diagonal: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let p = triangle_len(self.n);
        let terms = part(&self.table, p * (p + 1), self.n * (1 + 2 * self.n));
        let of = self.sector(Sets {
            alpha,
            beta,
            layout: Layout::Full,
        });
        let over = self.over(0, 0).map(|space| space.rows);
        launch::diagonal(gpu, of, over, self.e_core, &terms, diagonal)
    }

    /// The spin-summed 1-RDM `γ_tu = ⟨c|E_tu|c⟩` of the one vector `c`, of
    /// `dim(layout)`, into `gamma`, `n × n` and symmetric, PySCF's
    /// `make_rdm1`, on `gpu`'s stream with its BLAS, in `scratch`: the
    /// library's [`fb_ci_gather_d`](crate::fb_ci_gather_d), a gemv a chunk
    /// and [`fb_ci_unpack_rdm1`](crate::fb_ci_unpack_rdm1). Needs no
    /// integrals. In [`Layout::Symmetric`] the gather walks the triangle's
    /// rows alone, each off-diagonal one scaled by √2, which with the packed
    /// c's own √2 gives each the weight of itself and its mirror. Over a
    /// restricted space the gather walks the space's rows, since γ reads D
    /// there alone. A `scratch` shorter than
    /// [`scratch_len`](Sigma::scratch_len) takes D a narrower chunk at a
    /// time.
    ///
    /// # Errors
    /// The failure of an enqueue, a launch or a gemv; `Unsupported` for a
    /// `scratch` under the packed sums and one row of D, `n (n + 1)`
    /// doubles.
    #[debug_requires(
        eq!(alpha.n_orbitals(), self.n) && eq!(beta.n_orbitals(), self.n)
            && eq!((alpha.strings().len(), alpha.replacements().len()), self.shape[0])
            && eq!((beta.strings().len(), beta.replacements().len()), self.shape[1]),
        "the sets this sigma was made for"
    )]
    #[debug_requires(
        self.space.is_none() || alpha.dimensions() == self.space,
        "alpha carries the tables of this sigma's space"
    )]
    #[debug_requires(
        layout == Layout::Full || self.shape[0] == self.shape[1],
        "the symmetric layout is over one set for both spins"
    )]
    #[debug_requires(
        layout == Layout::Full || self.space.is_none(),
        "the symmetric layout is not over a space of more than one block"
    )]
    #[debug_requires(eq!(c.len(), self.dim(layout)), "c is one vector")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the two sets, the vector and the scratch"
    )]
    pub fn rdm1(
        &self,
        gpu: &GpuResources,
        alpha: &DeviceStringSet,
        beta: &DeviceStringSet,
        layout: Layout,
        c: &impl DeviceSlice<f64>,
        gamma: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let of = self.sector(Sets {
            alpha,
            beta,
            layout,
        });
        let (n, p) = (self.n, triangle_len(self.n));
        let [rows, extended] = rows(self.shape, self.space, layout);
        // A chunk of D as wide as the scratch holds, which whole is
        // `scratch_len`'s chunk or wider.
        let chunk = chunk(n, extended).min(scratch.len().saturating_sub(p) / p);
        if chunk == 0 {
            return Err(Error::unsupported(format!(
                "ci rdm1: {} doubles of scratch are under the packed sums and one row of D, {}",
                scratch.len(),
                2 * p
            )));
        }
        // The packed sums, then D for one chunk.
        let (mut packed, mut d) = split_at_mut(scratch, p);
        // The first chunk's gemv overwrites the sums, every later one adds.
        for begin in (0..rows).step_by(chunk) {
            let count = chunk.min(rows - begin);
            let mut dc = part_mut(&mut d, 0, count * p);
            gpu.stream().zero(&mut dc)?;
            let filled = launch::Rows { begin, count };
            launch::gather_d(gpu, of, self.over(0, 0), filled, true, c, &mut dc)?;
            let beta_sum = if begin == 0 { 0.0 } else { 1.0 };
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "gather_d's contracts: the rows' end fits an i32, and n is at most 64"
            )]
            let (ci, pi) = (count as i32, p as i32);
            gpu.gemv(
                OP_T,
                ci,
                pi,
                1.0,
                &dc,
                ci,
                &part(c, begin, count),
                beta_sum,
                &mut packed,
            )?;
        }
        launch::unpack_rdm1(gpu, n, &packed, gamma)
    }
}
