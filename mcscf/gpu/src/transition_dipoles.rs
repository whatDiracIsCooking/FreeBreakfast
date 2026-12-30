//! Computes the dipoles between two sets of CI states over one set of
//! orbitals.
//!
//! The states are a restricted reference's roots J and a CASCI's roots I in
//! the same three subspaces at limits of their own (`docs/rasscf.md`,
//! "Transition dipoles"), on gpu0: the body of `fb-steps`' `[rasci]
//! transition_dipoles`.
//!
//! The two spaces are laid over the string sets of the smallest space that
//! holds both ([`Spaces`]). A vector's elements run over its own space's
//! blocks, whose order and lengths the wider sets do not change, so a
//! vector solved over its own sets is read as it is and copied block by
//! block ([`Space::embed`]).
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] and carved once a body ([`Spans::carve`]); r, C, the
//! vectors and the device copy of the sets are the caller's.

use contracts::debug_requires;
use fb_ci::rdm::{scratch_len, trans_rdm1};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, OP_N, OP_T, Part, part, part_mut};
use fb_core_gpu::turn_read;

use crate::as_i32;
use crate::ras::Spec;

/// The GPU the dipoles run on: the privileged one.
const GPU0: usize = 0;

/// The numbers of a pair of states: its overlap, then its dipole's x, y
/// and z.
pub const PER_PAIR: usize = 4;

/// The two spaces and the smallest that holds both, over that one's sets.
///
/// ```
/// use fb_mcscf::{ras::Spec, transition_dipoles::Spaces};
///
/// // A ground state at up to one hole in the 1s, and exactly one.
/// let ground = Spec::new([1, 4, 0], (3, 3), (0, Some(1)), None).unwrap();
/// let holed = Spec::new([1, 4, 0], (3, 3), (1, Some(1)), None).unwrap();
/// let spaces = Spaces::new(&ground, &holed).unwrap();
/// assert_eq!(spaces.both().dimension(), 84);
/// assert_eq!(spaces.dimensions(), (84, 48));
/// ```
pub struct Spaces {
    sets: (StringSet, StringSet),
    from: Space,
    to: Space,
    both: Space,
}

impl Spaces {
    /// Those of `from`, the states J, and `to`, the states I.
    ///
    /// # Errors
    /// [`StringSet::restricted`]'s and [`Space::new`]'s refusals.
    #[debug_requires(
        from.ras() == to.ras() && from.nelec() == to.nelec(),
        "the two are over the same subspaces and electrons"
    )]
    pub fn new(from: &Spec, to: &Spec) -> Result<Spaces> {
        let ([n1, n2, n3], (na, nb)) = (to.ras(), to.nelec());
        let least = from.min_holes().min(to.min_holes());
        let holes = from.max_holes().max(to.max_holes());
        let electrons = from.max_electrons().max(to.max_electrons());
        let set = |n_e| StringSet::restricted(n1 + n2 + n3, n_e, n1, n3, holes, electrons);
        let (alpha, beta) = (set(na)?, set(nb)?);
        let over = |s: &Spec| {
            let limits = (s.min_holes(), s.max_holes(), s.max_electrons());
            Space::new(&alpha, &beta, limits.0, limits.1, limits.2)
        };
        Ok(Spaces {
            from: over(from)?,
            to: over(to)?,
            both: Space::new(&alpha, &beta, least, holes, electrons)?,
            sets: (alpha, beta),
        })
    }

    /// The α and the β strings the three spaces are over, for the device
    /// copy [`Tenants::run`] takes.
    #[must_use]
    pub fn sets(&self) -> &(StringSet, StringSet) {
        &self.sets
    }

    /// The space that holds both, whose tables that copy carries.
    #[must_use]
    pub fn both(&self) -> &Space {
        &self.both
    }

    /// The lengths of a vector J and of a vector I.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.from.dimension(), self.to.dimension())
    }
}

/// What the dipoles are over.
#[derive(Clone, Copy)]
struct Shape {
    n_ao: usize,
    n_core: usize,
    n_act: usize,
    /// The states J, then I.
    roots: (usize, usize),
}

impl Shape {
    fn pairs(&self) -> usize {
        self.roots.0 * self.roots.1
    }

    fn occupied(&self) -> usize {
        self.n_core + self.n_act
    }

    /// The overlaps, each pair's γ, and r's three matrices over the core
    /// and active orbitals.
    fn results(&self) -> [usize; 3] {
        let gammas = self.pairs() * self.n_act.pow(2);
        [self.pairs(), gammas, 3 * self.occupied().pow(2)]
    }
}

/// The dipoles' tenants of the caller's scratch: the one layout
/// `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    vectors: Span<f64>,
    half: Span<f64>,
    rdm: Span<f64>,
    results: Span<f64>,
    h_results: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, over
    /// `spaces` at `n_ao` AOs and `n_core` core orbitals, for `roots.0`
    /// states J and `roots.1` states I. On gpu0: every vector in the space
    /// that holds both, r half transformed, the RDM's scratch and the
    /// results; pinned, the results' host end.
    #[must_use]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        spaces: &Spaces,
        (n_ao, n_core): (usize, usize),
        roots: (usize, usize),
    ) -> Spans {
        let n_act = spaces.sets.0.n_orbitals();
        let shape = Shape {
            n_ao,
            n_core,
            n_act,
            roots,
        };
        let dim = spaces.both.dimension();
        let results = shape.results().iter().sum();
        Spans {
            shape,
            vectors: device.span(dim * (roots.0 + roots.1)),
            half: device.span(n_ao * shape.occupied()),
            rdm: device.span(scratch_len(n_act, dim)),
            results: device.span(results),
            h_results: pinned.span(results),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            vectors: scratch.device(GPU0, self.vectors),
            half: scratch.device(GPU0, self.half),
            rdm: scratch.device(GPU0, self.rdm),
            results: scratch.device(GPU0, self.results),
            h_results: scratch.pinned(GPU0, self.h_results),
        }
    }
}

/// The dipoles' tenants for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    vectors: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    rdm: DeviceScratch<'a, f64>,
    results: DeviceScratch<'a, f64>,
    h_results: PinnedScratch<'a, f64>,
}

impl Tenants<'_> {
    /// Each pair's overlap and dipole into `out`, [`PER_PAIR`] numbers a
    /// pair, (J, I) at `J n_I + I`, atomic units:
    ///
    /// ```text
    /// ⟨J|μ|I⟩ = −Σ_tu r_tu ⟨J|E_tu|I⟩ + ⟨J|I⟩ (nuclear − 2 Σ_i r_ii)
    /// ```
    ///
    /// `r` is the x, y and z matrices over the AOs about some origin,
    /// `nuclear` the charges' dipole about the same one, `c` the core and
    /// active orbitals, and `vectors` the states J and I, each set one
    /// after another in its own space. `sets` is the device copy of
    /// [`Spaces::sets`] with [`Spaces::both`]'s tables.
    ///
    /// # Errors
    /// The failure of an enqueue, a launch, a gemm or the read.
    #[debug_requires(
        eq!(r.len(), 3 * self.shape.n_ao * self.shape.n_ao)
            && eq!(c.len(), self.shape.n_ao * self.shape.occupied()),
        "r is three n_ao × n_ao matrices and C the core and active orbitals"
    )]
    #[debug_requires(
        eq!(vectors.0.len(), spaces.dimensions().0 * self.shape.roots.0)
            && eq!(vectors.1.len(), spaces.dimensions().1 * self.shape.roots.1),
        "the vectors are the states', each in its own space"
    )]
    #[debug_requires(eq!(out.len(), PER_PAIR * self.shape.pairs()), "out is a row a pair")]
    pub fn run(
        mut self,
        gpu: &GpuResources,
        (spaces, sets): (&Spaces, (&DeviceStringSet, &DeviceStringSet)),
        (r, nuclear): (Part<'_, f64>, [f64; 3]),
        c: Part<'_, f64>,
        vectors: (Part<'_, f64>, Part<'_, f64>),
        out: &mut [f64],
    ) -> Status {
        let s = self.shape;
        let (n, m, a) = (s.n_ao, s.occupied(), s.n_act);
        let (rows, columns) = s.roots;
        let dim = spaces.both.dimension();
        let stream = gpu.stream();
        let [overlaps, gammas, _] = s.results();

        // Every vector in the space that holds both, J's then I's.
        let (from, to) = (&spaces.from, &spaces.to);
        let own = (0..rows)
            .map(|j| (from, vectors.0, j))
            .chain((0..columns).map(|i| (to, vectors.1, i)));
        for (k, (space, block, at)) in own.enumerate() {
            let len = space.dimension();
            let mut wide = part_mut(&mut self.vectors, k * dim, dim);
            space.embed(
                stream,
                &spaces.both,
                &part(&block, at * len, len),
                &mut wide,
            )?;
        }

        // ⟨J|I⟩, and γ^JI a pair.
        let bras = part(&self.vectors, 0, rows * dim);
        let kets = part(&self.vectors, rows * dim, columns * dim);
        let (d, nj, ni) = (as_i32(dim)?, as_i32(rows)?, as_i32(columns)?);
        let mut into = part_mut(&mut self.results, 0, overlaps);
        gpu.gemm(
            OP_T, OP_N, nj, ni, d, 1.0, &bras, d, &kets, d, 0.0, &mut into, nj,
        )?;
        for j in 0..rows {
            for i in 0..columns {
                let at = overlaps + (j * columns + i) * a * a;
                trans_rdm1(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &part(&bras, j * dim, dim),
                    &part(&kets, i * dim, dim),
                    &mut part_mut(&mut self.results, at, a * a),
                    &mut self.rdm,
                )?;
            }
        }

        // r over the core and active orbitals.
        let (n_i, m_i) = (as_i32(n)?, as_i32(m)?);
        for k in 0..3 {
            let rk = part(&r, k * n * n, n * n);
            let half = &mut self.half;
            gpu.gemm(
                OP_N, OP_N, n_i, m_i, n_i, 1.0, &rk, n_i, &c, n_i, 0.0, half, n_i,
            )?;
            let at = overlaps + gammas + k * m * m;
            let mut mo = part_mut(&mut self.results, at, m * m);
            gpu.gemm(
                OP_T, OP_N, m_i, m_i, n_i, 1.0, &c, n_i, half, n_i, 0.0, &mut mo, m_i,
            )?;
        }

        let host = turn_read!(stream.download(self.h_results, &self.results)?)?;
        let (overlap, rest) = host.split_at(overlaps);
        let (gamma, r) = rest.split_at(gammas);
        for (k, pair) in out.as_chunks_mut::<PER_PAIR>().0.iter_mut().enumerate() {
            let (j, i) = (k / columns, k % columns);
            pair[0] = overlap[j + rows * i];
            let gamma = &gamma[k * a * a..][..a * a];
            for (x, mu) in pair[1..].iter_mut().enumerate() {
                let r = &r[x * m * m..][..m * m];
                let core: f64 = (0..s.n_core).map(|p| r[p * (m + 1)]).sum();
                let active: f64 = (gamma.iter().enumerate())
                    .map(|(tu, g)| g * r[(s.n_core + tu / a) + m * (s.n_core + tu % a)])
                    .sum();
                *mu = overlap[j + rows * i] * (nuclear[x] - 2.0 * core) - active;
            }
        }
        Ok(())
    }
}
