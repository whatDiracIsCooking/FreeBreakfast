//! A fixed-rank domain's quasi-canonical PAOs to first order (#6099;
//! `../README.md`, "The Hessian", "The frames"): the tangent of
//! `fb_dlpno_mp2::pao`'s [`Paos::domain_at_rank`] along one direction v,
//! `(S̃_D^v, F̃_D^v) → (T^v, φ^v)`.
//!
//! With `S̃_D = V s Vᵀ`, k the kept and x the dropped eigenvectors, and
//! `T = V_k R`,
//!
//! `T^v = −½ T (Tᵀ S̃^v T) + V_x η R`, `η = V_xᵀ S̃^v V_k / (s_k − s_x)`.
//!
//! **The frame.** The first term keeps T orthonormal, the second turns the
//! span; no rotation inside it is added, so `φ = Tᵀ F̃ T` does not stay
//! diagonal, `φ^v` is a whole matrix, and no `1 / (ε_a − ε_b)` or
//! `1 / (s_a − s_b)` inside a set appears. Only what a rotation of the
//! domain's PAOs leaves alone (`T Tᵀ`, `T φ Tᵀ`) is the forward's
//! derivative.
//!
//! `notes/domain.md` is the account.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pao::{Domain, Paos};

use crate::pno::{add, over_gaps, symmetrized};

/// A domain's derivatives along v, `m` quasi-canonical PAOs over its `d`
/// redundant ones.
#[derive(Clone, Debug)]
pub struct DomainTangent {
    /// `T^v`, laid out as `Domain::transform`, `d × m`.
    pub transform: Vec<f64>,
    /// `φ^v` of the whole `φ = Tᵀ F̃_D T`, column-major `m × m`, symmetric to
    /// the bit. φ itself is `diag(Domain::energies)`.
    pub fock: Vec<f64>,
    /// `Tᵀ S̃_D^v T`, `m × m`: the frame's metric, `R^v = −½ R` times it.
    pub metric: Vec<f64>,
    /// The overlap's eigenvectors at the rank and their turn across it, for
    /// `domain_adjoint`; none when nothing is dropped, or nothing kept.
    pub span: Option<Span>,
}

/// A domain overlap's eigendecomposition at the frozen rank, and the kept
/// span's turn along v.
#[derive(Clone, Debug)]
pub struct Span {
    /// All `d` overlap eigenvalues, ascending: the `d − m` dropped `s_x`,
    /// then the `m` kept `s_k`.
    pub values: Vec<f64>,
    /// Their eigenvectors, column-major `d × d`: `V_x`, then `V_k`.
    pub vectors: Vec<f64>,
    /// `R = V_kᵀ T`, `m × m`.
    pub within: Vec<f64>,
    /// `η_xk = (V_xᵀ S̃_D^v V_k)_xk / (s_k − s_x)`, `(d − m) × m`:
    /// `V_k^v = V_x η`, `V_x^v = −V_k ηᵀ`.
    pub turn: Vec<f64>,
}

impl Span {
    /// The number of eigenvectors dropped, `d − m`.
    #[must_use]
    pub fn dropped(&self) -> usize {
        self.values.len() - self.within.len().isqrt()
    }

    /// The dropped eigenvectors `V_x`, `d × (d − m)`, and the kept `V_k`,
    /// `d × m`.
    #[must_use]
    pub fn split(&self) -> (&[f64], &[f64]) {
        self.vectors.split_at(self.values.len() * self.dropped())
    }

    /// The smallest kept eigenvalue less the largest dropped, positive.
    #[must_use]
    pub fn gap(&self) -> f64 {
        let dropped = self.dropped();
        self.values[dropped] - self.values[dropped - 1]
    }
}

/// The gap across the rank, relative to the largest overlap eigenvalue, at
/// or below which it is rounding: `../mp2_gradient`'s `pao`'s.
const GAP_FLOOR: f64 = 1e-12;

/// `T^v` and `φ^v` of `domain`, `paos`' own at its frozen rank, from
/// `[S̃^v, F̃^v]` over all the redundant PAOs, each `nao × nao` and
/// symmetric; only the domain's block is read.
///
/// # Errors
///
/// [`Error::numerical`] naming the domain's atoms, if the overlap
/// eigenvalues on the two sides of the rank are equal to 1e-12 of the
/// largest; and if the eigendecomposition does not converge.
#[debug_requires(eq!(paos_v[0].len(), paos.nao * paos.nao), "S̃^v is nao × nao")]
#[debug_requires(eq!(paos_v[1].len(), paos.nao * paos.nao), "F̃^v is nao × nao")]
#[debug_requires(domain.paos.iter().all(|&mu| lt!(mu, paos.nao)), "the domain is of these PAOs")]
pub fn domain_tangent(paos: &Paos, domain: &Domain, paos_v: [&[f64]; 2]) -> Result<DomainTangent> {
    let (d, m) = (domain.paos.len(), domain.len());
    let (dd, dm, mm) = ((d, d), (d, m), (m, m));
    let t = &domain.transform;
    let [overlap_v, fock_v] = paos_v.map(|full| block(full, paos.nao, &domain.paos));

    let st = matmul(&overlap_v, dd, false, t, dm, false);
    let metric = symmetrized(&matmul(t, dm, true, &st, dm, false), m);
    let mut t_v = matmul(t, dm, false, &metric, mm, false);
    t_v.iter_mut().for_each(|x| *x *= -0.5);
    let span = span(paos, domain, &overlap_v)?;
    if let Some(span) = &span {
        let x = d - m;
        let turned = matmul(&span.turn, (x, m), false, &span.within, mm, false);
        let out = matmul(span.split().0, (d, x), false, &turned, (x, m), false);
        add(&mut t_v, 1.0, &out);
    }

    // φ^v = Tᵀ F̃^v T + T^vᵀ F̃ T + its transpose.
    let fock = block(&paos.fock, paos.nao, &domain.paos);
    let ft = matmul(&fock, dd, false, t, dm, false);
    let mut phi_v = matmul(&t_v, dm, true, &ft, dm, false);
    phi_v.iter_mut().for_each(|x| *x *= 2.0);
    let fv_t = matmul(&fock_v, dd, false, t, dm, false);
    add(&mut phi_v, 1.0, &matmul(t, dm, true, &fv_t, dm, false));
    Ok(DomainTangent {
        transform: t_v,
        fock: symmetrized(&phi_v, m),
        metric,
        span,
    })
}

/// The domain overlap's span at `domain`'s rank, and its turn along the
/// domain's block `overlap_v`.
fn span(paos: &Paos, domain: &Domain, overlap_v: &[f64]) -> Result<Option<Span>> {
    let (d, m) = (domain.paos.len(), domain.len());
    let x = d - m;
    if m == 0 || x == 0 {
        return Ok(None);
    }
    // Ascending: the dropped eigenvectors first, then the kept.
    let (values, vectors) = eigh(&block(&paos.overlap, paos.nao, &domain.paos), d)?;
    if values[x] - values[x - 1] <= GAP_FLOOR * values[d - 1] {
        let mut atoms: Vec<usize> = domain.paos.iter().map(|&mu| paos.atoms[mu]).collect();
        atoms.sort_unstable();
        atoms.dedup();
        return Err(Error::numerical(format!(
            "the domain of atoms {atoms:?} ({m} of {d} PAOs): its overlap eigenvalues {:e} and \
             {:e} on the two sides of rank {m} are degenerate, so its span has no derivative",
            values[x - 1],
            values[x],
        )));
    }
    let (dropped, kept) = vectors.split_at(x * d);
    let within = matmul(kept, (d, m), true, &domain.transform, (d, m), false);
    let along = matmul(overlap_v, (d, d), false, kept, (d, m), false);
    let mut turn = matmul(dropped, (d, x), true, &along, (d, m), false);
    over_gaps(&values, x, &mut turn);
    Ok(Some(Span {
        values,
        vectors,
        within,
        turn,
    }))
}

/// The `list × list` block of the `n × n` matrix `full`.
pub(crate) fn block(full: &[f64], n: usize, list: &[usize]) -> Vec<f64> {
    list.iter()
        .flat_map(|&nu| list.iter().map(move |&mu| full[mu + nu * n]))
        .collect()
}
